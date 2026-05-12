// 如果启用了 mkl 特性，导入 Intel MKL 库
#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

// 如果启用了 accelerate 特性，导入 Accelerate 库（用于苹果设备上的性能优化）
#[cfg(feature = "accelerate")]
extern crate accelerate_src;

// 导入必要的库
use clap::Parser; // 用于解析命令行参数
use std::io::Write; // 用于标准输出的刷新操作
use tokenizers::Tokenizer; // 用于文本分词的库

// 导入 candle 相关的库（用于机器学习模型的运行）
use candle::quantized::gguf_file; // 用于读取 GGUF 格式的量化模型
use candle::Tensor; // 张量类型，模型的基本数据结构
use candle_transformers::generation::{LogitsProcessor, Sampling}; // 用于文本生成和采样

// 导入模型相关的库
use candle_examples::token_output_stream::TokenOutputStream; // 用于从模型输出生成文本
use candle_transformers::models::quantized_qwen3::ModelWeights as Qwen3; // Qwen3 模型权重结构

// 定义常量
// 本地模型目录路径
const QWEN3_LOCAL_DIR: &str = "/Qwen_Qwen3-0.6B-GGUF";
// 模型文件名
const QWEN3_MODEL_FILE: &str = "qwen3-0.6b-q4_k_m.gguf";
// 分词器文件名
const QWEN3_TOKENIZER_FILE: &str = "qwen3_0.6b_tokenizer.json";
// 默认提示文本
const DEFAULT_PROMPT: &str = "Write a Rust function to calculate the factorial of a given number.";

// 定义命令行参数结构
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// 初始提示文本
    #[arg(long)]
    prompt: Option<String>,

    /// 要生成的样本长度（以标记数计算）
    #[arg(short = 'n', long, default_value_t = 8000)]
    sample_len: usize,

    /// 分词器配置（JSON 格式）
    #[arg(long)]
    tokenizer: Option<String>,

    /// 用于生成样本的温度，使用 0 表示贪婪采样（总是选择概率最高的标记）
    #[arg(long, default_value_t = 0.8)]
    temperature: f64,

    /// 核采样概率截断值（Top-p 采样）
    #[arg(long)]
    top_p: Option<f64>,

    /// 只在 Top-K 个样本中采样
    #[arg(long)]
    top_k: Option<usize>,

    /// 生成随机样本时使用的种子
    #[arg(long, default_value_t = 299792458)]
    seed: u64,

    /// 启用跟踪（生成 trace-timestamp.json 文件，用于性能分析）
    #[arg(long)]
    tracing: bool,

    /// 是否分别处理提示元素
    #[arg(long)]
    split_prompt: bool,

    /// 即使 GPU 可用，也在 CPU 上运行
    #[arg(long)]
    cpu: bool,

    /// 应用于重复标记的惩罚，1.0 表示无惩罚
    #[arg(long, default_value_t = 1.1)]
    repeat_penalty: f32,

    /// 考虑重复惩罚的上下文大小（检查最近多少个标记）
    #[arg(long, default_value_t = 64)]
    repeat_last_n: usize,

    /// 限制生成的token数量，达到该数量才会结束输出
    #[arg(long, required = true)]
    limited_length: usize,
}

// 格式化大小函数：将字节大小转换为更易读的格式（B, KB, MB, GB）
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

// 主函数
fn main() -> anyhow::Result<()> {
    // 导入用于性能分析的库
    use tracing_chrome::ChromeLayerBuilder;
    use tracing_subscriber::prelude::*;

    // 解析命令行参数
    let args = Args::parse();

    // 设置跟踪（如果启用）
    let _guard = if args.tracing {
        let (chrome_layer, guard) = ChromeLayerBuilder::new().build();
        tracing_subscriber::registry().with(chrome_layer).init();
        Some(guard)
    } else {
        None
    };

    // 打印硬件特性支持情况
    println!(
        "avx: {}, neon: {}, simd128: {}, f16c: {}",
        candle::utils::with_avx(),     // 是否支持 AVX 指令集
        candle::utils::with_neon(),    // 是否支持 NEON 指令集
        candle::utils::with_simd128(), // 是否支持 SIMD128 指令集
        candle::utils::with_f16c()     // 是否支持 F16C 指令集
    );

    // 打印生成参数信息
    println!(
        "temp: {:.2} repeat-penalty: {:.2} repeat-last-n: {}",
        args.temperature, args.repeat_penalty, args.repeat_last_n
    );

    // 设置模型路径
    let model_path = std::path::PathBuf::from(format!("{}/{}", QWEN3_LOCAL_DIR, QWEN3_MODEL_FILE));
    println!("正在从本地路径加载模型: {:?}", model_path);

    // 打开模型文件
    let mut file = std::fs::File::open(&model_path)?;

    // 记录加载开始时间
    let start = std::time::Instant::now();

    // 获取运行设备（CPU 或 GPU）
    let device = candle_examples::device(args.cpu)?;

    // 加载并构建模型
    let mut model = {
        // 读取 GGUF 模型内容
        let model_content =
            gguf_file::Content::read(&mut file).map_err(|e| e.with_path(&model_path))?;

        // 计算模型总大小
        let mut total_size_in_bytes = 0;
        for (_, tensor) in model_content.tensor_infos.iter() {
            let elem_count = tensor.shape.elem_count();
            total_size_in_bytes +=
                elem_count * tensor.ggml_dtype.type_size() / tensor.ggml_dtype.block_size();
        }

        // 打印模型加载信息
        println!(
            "loaded {:?} tensors ({}) in {:.2}s",
            model_content.tensor_infos.len(),
            &format_size(total_size_in_bytes),
            start.elapsed().as_secs_f32(),
        );

        // 从 GGUF 内容创建 Qwen3 模型权重
        Qwen3::from_gguf(model_content, &mut file, &device)?
    };
    println!("model built");

    // 加载分词器
    let tokenizer_path = match &args.tokenizer {
        Some(config) => std::path::PathBuf::from(config),
        None => std::path::PathBuf::from(format!("{}/{}", QWEN3_LOCAL_DIR, QWEN3_TOKENIZER_FILE)),
    };
    println!("正在从本地路径加载分词器: {:?}", tokenizer_path);
    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;

    // 创建标记输出流
    let mut tos = TokenOutputStream::new(tokenizer);

    // 获取提示文本
    let prompt_str = args
        .prompt
        .clone()
        .unwrap_or_else(|| DEFAULT_PROMPT.to_string());

    // 为 Qwen3 模型格式化提示文本
    let prompt_str = format!("<|im_start|>user\n{prompt_str}<|im_end|>\n<|im_start|>assistant\n");
    print!("formatted prompt: {}", &prompt_str);

    // 将提示文本编码为标记
    let tokens = tos
        .tokenizer()
        .encode(prompt_str, true)
        .map_err(anyhow::Error::msg)?;

    let tokens = tokens.get_ids();

    // 计算要生成的标记数量
    let to_sample = args.sample_len.saturating_sub(1);

    // 存储所有生成的标记
    let mut all_tokens = vec![];

    // 创建 logits 处理器，用于从模型输出中采样下一个标记
    let mut logits_processor = {
        let temperature = args.temperature;
        // 根据温度和采样方法创建采样器
        let sampling = if temperature <= 0. {
            Sampling::ArgMax // 如果温度为 0，使用贪婪采样
        } else {
            match (args.top_k, args.top_p) {
                (None, None) => Sampling::All { temperature }, // 使用所有 logits 采样
                (Some(k), None) => Sampling::TopK { k, temperature }, // Top-K 采样
                (None, Some(p)) => Sampling::TopP { p, temperature }, // Top-P (nucleus) 采样
                (Some(k), Some(p)) => Sampling::TopKThenTopP { k, p, temperature }, // 结合 Top-K 和 Top-P
            }
        };
        // 创建 logits 处理器
        LogitsProcessor::from_sampling(args.seed, sampling)
    };

    // 记录提示处理开始时间
    let start_prompt_processing = std::time::Instant::now();

    // 根据提示获取第一个生成的标记
    let mut next_token = if !args.split_prompt {
        // 如果不是分割处理提示，将整个提示作为一个批处理
        let input = Tensor::new(tokens, &device)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?;
        let logits = logits.squeeze(0)?;
        logits_processor.sample(&logits)?
    } else {
        // 如果是分割处理提示，逐个处理每个标记
        let mut next_token = 0;
        for (pos, token) in tokens.iter().enumerate() {
            let input = Tensor::new(&[*token], &device)?.unsqueeze(0)?;
            let logits = model.forward(&input, pos)?;
            let logits = logits.squeeze(0)?;
            next_token = logits_processor.sample(&logits)?
        }
        next_token
    };

    // 计算提示处理时间
    let prompt_dt = start_prompt_processing.elapsed();

    // 将第一个生成的标记添加到结果中
    all_tokens.push(next_token);

    // 输出第一个生成的标记
    if let Some(t) = tos.next_token(next_token)? {
        print!("{t}");
        std::io::stdout().flush()?;
    }

    // 获取 Qwen3 模型的 EOS (End of Sequence) 标记
    let eos_token = *tos.tokenizer().get_vocab(true).get("<|im_end|>").unwrap();

    // 记录生成开始时间
    let start_post_prompt = std::time::Instant::now();

    // 已生成的标记数和采样的标记数
    let mut sampled = 0;
    let mut generated_tokens = 0;

    // 主要生成循环
    for index in 0..to_sample {
        // 将上一个生成的标记作为输入
        let input = Tensor::new(&[next_token], &device)?.unsqueeze(0)?;

        // 获取模型的预测结果
        let logits = model.forward(&input, tokens.len() + index)?;
        let logits = logits.squeeze(0)?;

        // 应用重复惩罚
        let logits = if args.repeat_penalty == 1. {
            logits // 如果惩罚为 1，不改变 logits
        } else {
            // 否则，计算惩罚窗口并应用惩罚
            let start_at = all_tokens.len().saturating_sub(args.repeat_last_n);
            candle_transformers::utils::apply_repeat_penalty(
                &logits,
                args.repeat_penalty,
                &all_tokens[start_at..],
            )?
        };

        // 采样下一个标记
        next_token = logits_processor.sample(&logits)?;

        // 将生成的标记添加到结果中
        all_tokens.push(next_token);

        // 输出生成的标记
        if let Some(t) = tos.next_token(next_token)? {
            print!("{t}");
            std::io::stdout().flush()?;
        }

        // 更新统计信息
        sampled += 1;
        generated_tokens += 1;

        // 每生成 100 个标记，输出一次统计信息
        if generated_tokens % 100 == 0 {
            let dt = start_post_prompt.elapsed();
            print!(
                "\x1b[31m$@#现在已经运行了{:?}，已经生成了{}个tokens，平均生成速度是{:.2} token/s!$@#\x1b[0m",
                dt,
                generated_tokens,
                generated_tokens as f64 / dt.as_secs_f64(),
            );
        }

        // 只有当生成的token数量等于limited_length时才结束
        if generated_tokens == args.limited_length {
            break;
        }

        // 移除EOS检测，确保不会因为生成EOS而提前结束
        // if next_token == eos_token {
        //     break;
        // };
    }

    // 解码任何剩余的标记
    if let Some(rest) = tos.decode_rest().map_err(candle::Error::msg)? {
        print!("{rest}");
    }
    std::io::stdout().flush()?;

    // 输出最终统计信息
    let dt = start_post_prompt.elapsed();
    print!(
        "\x1b[31m$@#现在已经运行了{:?}，已经生成了{}个tokens，平均生成速度是{:.2} token/s!$@#\x1b[0m",
        dt,
        generated_tokens,
        generated_tokens as f64 / dt.as_secs_f64(),
    );

    // 打印提示处理和生成速度统计
    println!(
        "\n\n{:4} prompt tokens processed: {:.2} token/s",
        tokens.len(),
        tokens.len() as f64 / prompt_dt.as_secs_f64(),
    );
    println!(
        "{sampled:4} tokens generated: {:.2} token/s",
        sampled as f64 / dt.as_secs_f64(),
    );

    Ok(())
}
