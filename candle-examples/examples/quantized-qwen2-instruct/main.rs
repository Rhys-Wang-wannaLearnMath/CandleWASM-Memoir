#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use anyhow::{Error as E, Result}; // 导入 `anyhow` 库的 `Error` 和 `Result`，用于错误处理
use clap::{Parser, ValueEnum};
use std::io::Write;
use tokenizers::Tokenizer;

use candle::quantized::gguf_file;
use candle::Tensor;
use candle_transformers::generation::{LogitsProcessor, Sampling};

use candle_examples::token_output_stream::TokenOutputStream;
use candle_transformers::models::quantized_qwen2::ModelWeights as Qwen2;

const DEFAULT_PROMPT: &str = "Write a function to count prime numbers up to N. ";

// 定义支持的模型类型
#[derive(Clone, Debug, Copy, PartialEq, Eq, ValueEnum)]
enum Which {
    #[value(name = "0.5b")]
    W2_0_5b, // Qwen 第二代模型，参数大小为 0.5 billion
    #[value(name = "1.5b")]
    W2_1_5b, // Qwen 第二代模型，参数大小为 1.5 billion
    #[value(name = "7b")]
    W2_7b, // Qwen 第二代模型，参数大小为 7 billion
    #[value(name = "72b")]
    W2_72b, // Qwen 第二代模型，参数大小为 72 billion
}

// 解析命令行参数的结构体，包含文本生成的所有配置项
#[derive(Parser, Debug)] // 使用 `clap` 库的 `Parser` 宏生成命令行解析器
#[command(author, version, about, long_about = None)]
struct Args {
    /// GGUF 模型文件路径，一般为由 llama.cpp 的 quantize 命令生成的 .gguf 文件
    #[arg(long)]
    model: Option<String>,

    /// 初始提示文本，可使用 'interactive' 进行交互式输入
    /// 或 'chat' 进行保留历史记录的多轮对话
    #[arg(long)]
    prompt: Option<String>,

    /// 生成文本的最大长度（以 token 为单位）
    #[arg(short = 'n', long, default_value_t = 8000)]
    sample_len: usize,

    /// json 格式的分词器配置文件
    #[arg(long)]
    tokenizer: Option<String>,

    /// 生成采样的温度参数，设为 0 时使用贪婪采样
    #[arg(long, default_value_t = 0.8)]
    temperature: f64,

    /// 核采样概率截断（top-p）
    #[arg(long)]
    top_p: Option<f64>,

    /// 仅在前 K 个样本中采样（top-k）
    #[arg(long)]
    top_k: Option<usize>,

    /// 生成随机样本时使用的种子
    #[arg(long, default_value_t = 299792458)]
    seed: u64,

    /// 启用追踪（生成 trace-timestamp.json 文件）
    #[arg(long)]
    tracing: bool,

    /// 分别处理提示元素
    #[arg(long)]
    split_prompt: bool,

    /// 即使 GPU 可用也强制使用 CPU 运行
    #[arg(long)]
    cpu: bool,

    /// 重复 token 的惩罚系数，1.0 表示无惩罚
    #[arg(long, default_value_t = 1.5)]
    repeat_penalty: f32,

    /// 重复惩罚考虑的上下文大小
    #[arg(long, default_value_t = 64)]
    repeat_last_n: usize,

    /// 要使用的模型大小
    #[arg(long, default_value = "0.5b")]
    which: Which,
}

// 实现 Args 结构体的方法，用于获取分词器和模型
impl Args {
    // 获取分词器实例
    fn tokenizer(&self) -> Result<Tokenizer> {
        // 模型和分词器的本地文件路径
        let model_dir = "/Qwen_Qwen2-0.5B-GGUF";
        let tokenizer_path = match &self.tokenizer {
            Some(config) => std::path::PathBuf::from(config), // 使用用户指定的分词器文件
            None => std::path::PathBuf::from(format!("{}/qwen2_0.5b_tokenizer.json", model_dir)), // 若未指定，则使用默认路径
        };

        Tokenizer::from_file(tokenizer_path).map_err(E::msg)
    }

    // 获取模型文件路径
    fn model(&self) -> Result<std::path::PathBuf> {
        // 模型和分词器的本地文件路径
        let model_dir = "/Qwen_Qwen2-0.5B-GGUF";
        let model_path = match &self.model {
            Some(config) => std::path::PathBuf::from(config), // 使用用户指定的模型文件
            None => {
                // 根据选择的模型大小确定文件名
                let filename = match self.which {
                    Which::W2_0_5b => "qwen2-0_5b-instruct-q4_0.gguf",
                    Which::W2_1_5b => "qwen2-1_5b-instruct-q4_0.gguf",
                    Which::W2_7b => "qwen2-7b-instruct-q4_0.gguf",
                    Which::W2_72b => "qwen2-72b-instruct-q4_0.gguf",
                };
                std::path::PathBuf::from(format!("{}/{}", model_dir, filename)) // 若未指定，则使用默认路径
            }
        };
        Ok(model_path)
    }
}

// 格式化文件大小显示（bytes、KB、MB、GB）
fn format_size(size_in_bytes: usize) -> String {
    if size_in_bytes < 1_000 {
        format!("{}B", size_in_bytes)
    } else if size_in_bytes < 1_000_000 {
        format!("{:.2}KB", size_in_bytes as f64 / 1e3)
    } else if size_in_bytes < 1_000_000_000 {
        format!("{:.2}MB", size_in_bytes as f64 / 1e6)
    } else {
        format!("{:.2}GB", size_in_bytes as f64 / 1e9)
    }
}

// 文本生成结构体，类似于第一个示例中的 TextGeneration
struct TextGeneration {
    model: Qwen2,                      // 量化版 Qwen2 模型
    device: candle::Device,            // 运行设备（CPU 或 GPU）
    tokenizer: TokenOutputStream,      // 分词器输出流，用于文本生成
    logits_processor: LogitsProcessor, // logits 处理器，用于调整生成概率
    repeat_penalty: f32,               // 重复惩罚系数
    repeat_last_n: usize,              // 重复检测的最大 token 数
    split_prompt: bool,                // 是否拆分处理提示词
}

// 为 TextGeneration 实现初始化和运行文本生成的方法
impl TextGeneration {
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: Qwen2,
        tokenizer: Tokenizer,
        seed: u64,
        temperature: f64,
        top_p: Option<f64>,
        top_k: Option<usize>,
        repeat_penalty: f32,
        repeat_last_n: usize,
        split_prompt: bool,
        device: &candle::Device,
    ) -> Self {
        // 根据温度和采样参数创建 logits 处理器
        let sampling = if temperature <= 0. {
            Sampling::ArgMax
        } else {
            match (top_k, top_p) {
                (None, None) => Sampling::All { temperature },
                (Some(k), None) => Sampling::TopK { k, temperature },
                (None, Some(p)) => Sampling::TopP { p, temperature },
                (Some(k), Some(p)) => Sampling::TopKThenTopP { k, p, temperature },
            }
        };
        let logits_processor = LogitsProcessor::from_sampling(seed, sampling);

        Self {
            model,
            tokenizer: TokenOutputStream::new(tokenizer), // 初始化分词器输出流
            logits_processor,
            repeat_penalty,
            repeat_last_n,
            split_prompt,
            device: device.clone(),
        }
    }

    // 执行文本生成逻辑
    fn run(&mut self, prompt: &str, sample_len: usize) -> Result<()> {
        use std::io::Write; // 引入 `Write` trait 用于控制台输出

        // 1. 格式化指令提示词
        let prompt_str = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            prompt
        );
        print!("formatted instruct prompt: {}", &prompt_str);

        // 2. 编码提示文本，将字符串转换为 token ID 列表
        let tokens = self
            .tokenizer
            .tokenizer()
            .encode(prompt_str, true) // 对输入文本进行编码，`true`表示保留特殊tokens
            .map_err(E::msg)?
            .get_ids() // 提取编码结果中的 token ID
            .to_vec(); // 转换为可变的 `Vec` 以便后续处理

        // 3. 计算实际需要生成的 token 数量
        let to_sample = sample_len.saturating_sub(1);

        // 4. 跟踪所有生成的 token
        let mut all_tokens = vec![];

        // 5. 处理提示词并生成第一个 token
        let start_prompt_processing = std::time::Instant::now(); // 记录提示词处理开始时间
        let mut next_token = if !self.split_prompt {
            // 整体处理提示词
            let input = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let logits = self.model.forward(&input, 0)?;
            let logits = logits.squeeze(0)?;
            self.logits_processor.sample(&logits)?
        } else {
            // 逐个处理提示词 token
            let mut next_token = 0;
            for (pos, token) in tokens.iter().enumerate() {
                let input = Tensor::new(&[*token], &self.device)?.unsqueeze(0)?;
                let logits = self.model.forward(&input, pos)?;
                let logits = logits.squeeze(0)?;
                next_token = self.logits_processor.sample(&logits)?;
            }
            next_token
        };
        let prompt_dt = start_prompt_processing.elapsed(); // 记录提示词处理耗时

        // 6. 保存并输出第一个生成的 token
        all_tokens.push(next_token);
        if let Some(t) = self.tokenizer.next_token(next_token)? {
            print!("{t}");
            std::io::stdout().flush()?;
        }

        // 7. 获取终止 token ID
        let eos_token = *self
            .tokenizer
            .tokenizer()
            .get_vocab(true)
            .get("<|im_end|>")
            .unwrap();

        // 8. 开始生成剩余的 token
        let start_post_prompt = std::time::Instant::now(); // 记录生成开始时间
        let mut sampled = 0; // 跟踪已生成的 token 数量

        // 9. 主要生成循环
        for index in 0..to_sample {
            // 创建输入张量（只包含上一个生成的 token）
            let input = Tensor::new(&[next_token], &self.device)?.unsqueeze(0)?;

            // 执行模型前向传播
            let logits = self.model.forward(&input, tokens.len() + index)?;
            let logits = logits.squeeze(0)?;

            // 应用重复惩罚
            let logits = if self.repeat_penalty == 1. {
                logits // 若惩罚系数为1则不修改 logits
            } else {
                let start_at = all_tokens.len().saturating_sub(self.repeat_last_n); // 重复惩罚窗口起点
                candle_transformers::utils::apply_repeat_penalty(
                    &logits,
                    self.repeat_penalty,
                    &all_tokens[start_at..], // 应用于窗口内的 token
                )?
            };

            // 采样下一个 token
            next_token = self.logits_processor.sample(&logits)?;
            all_tokens.push(next_token);

            // 输出生成的 token
            if let Some(t) = self.tokenizer.next_token(next_token)? {
                print!("{t}");
                std::io::stdout().flush()?;
            }

            sampled += 1;

            // 如果生成了终止 token，则结束生成
            if next_token == eos_token {
                break;
            }

            // 每生成100个词记录一次
            if sampled % 100 == 0 {
                let dt = start_post_prompt.elapsed(); // 计算生成总时间
                print!(
                    "\x1b[31m$@#现在已经运行了{:?}，已经生成了{}个tokens，平均生成速度是{:.2} token/s!$@#\x1b[0m",
                    dt,
                    sampled,
                    sampled as f64 / dt.as_secs_f64(), // 计算生成速度
                );
            }
        }

        // 10. 处理剩余的 token
        if let Some(rest) = self.tokenizer.decode_rest().map_err(E::msg)? {
            print!("{rest}");
        }
        std::io::stdout().flush()?;

        // 11. 输出统计信息
        let dt = start_post_prompt.elapsed(); // 计算总生成时间
        print!(
            "\x1b[31m$@#现在已经运行了{:?}，已经生成了{}个tokens，平均生成速度是{:.2} token/s!$@#\x1b[0m",
            dt,
            sampled,
            sampled as f64 / dt.as_secs_f64(), // 计算生成速度
        );

        Ok(())
    }
}

// 主函数入口
fn main() -> Result<()> {
    use tracing_chrome::ChromeLayerBuilder; // 引入 `ChromeLayerBuilder`，用于性能追踪
    use tracing_subscriber::prelude::*; // 引入 `tracing_subscriber` 的相关模块，用于日志追踪

    let args = Args::parse(); // 解析命令行参数，生成 `Args` 结构体实例
    let _guard = if args.tracing {
        // 如果启用了追踪（`--tracing`），初始化 ChromeLayer 以记录追踪数据
        let (chrome_layer, guard) = ChromeLayerBuilder::new().build();
        tracing_subscriber::registry().with(chrome_layer).init(); // 将 chrome_layer 注册到日志订阅者中
        Some(guard) // 返回 guard 以保持追踪状态
    } else {
        None // 未启用追踪时，不进行任何操作
    };

    // 检查可用的硬件特性并打印
    println!(
        "avx: {}, neon: {}, simd128: {}, f16c: {}",
        candle::utils::with_avx(),     // 检查是否支持 AVX 指令集
        candle::utils::with_neon(),    // 检查是否支持 NEON 指令集
        candle::utils::with_simd128(), // 检查是否支持 SIMD128 指令集
        candle::utils::with_f16c()     // 检查是否支持 f16c 指令集
    );
    println!(
        "temp: {:.2} repeat-penalty: {:.2} repeat-last-n: {}",
        args.temperature,    // 打印温度参数
        args.repeat_penalty, // 打印重复惩罚参数
        args.repeat_last_n   // 打印重复检测的 token 数目
    );

    // 加载模型文件
    let model_path = args.model()?;
    let mut file = std::fs::File::open(&model_path)?;
    let start = std::time::Instant::now(); // 记录加载开始时间
    let device = candle_examples::device(args.cpu)?; // 选择设备（CPU 或 GPU）

    // 从 GGUF 文件加载模型
    let model = {
        let model =
            gguf_file::Content::read(&mut file).map_err(|e| e.with_path(model_path.clone()))?;

        // 计算模型大小
        let mut total_size_in_bytes = 0;
        for (_, tensor) in model.tensor_infos.iter() {
            let elem_count = tensor.shape.elem_count();
            total_size_in_bytes +=
                elem_count * tensor.ggml_dtype.type_size() / tensor.ggml_dtype.block_size();
        }

        // 打印模型加载信息
        println!(
            "loaded {:?} tensors ({}) in {:.2}s",
            model.tensor_infos.len(),
            &format_size(total_size_in_bytes),
            start.elapsed().as_secs_f32(),
        );

        // 从 GGUF 文件创建 Qwen2 模型
        Qwen2::from_gguf(model, &mut file, &device)?
    };
    println!("model built");

    // 加载分词器
    let tokenizer = args.tokenizer()?;

    // 确定提示文本
    let prompt_str = args.prompt.unwrap_or_else(|| DEFAULT_PROMPT.to_string());

    // 创建文本生成器
    let mut pipeline = TextGeneration::new(
        model,               // 设置已加载的模型
        tokenizer,           // 设置分词器
        args.seed,           // 设置随机种子
        args.temperature,    // 设置温度参数
        args.top_p,          // 设置 top-p 采样阈值
        args.top_k,          // 设置 top-k 采样参数
        args.repeat_penalty, // 设置重复惩罚系数
        args.repeat_last_n,  // 设置用于重复检测的 token 数目
        args.split_prompt,   // 是否拆分处理提示词
        &device,             // 指定设备
    );

    // 执行文本生成
    pipeline.run(&prompt_str, args.sample_len)?;

    Ok(())
}
