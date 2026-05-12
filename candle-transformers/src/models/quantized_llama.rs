//! Quantized llama model implementation with MemoirCache.
//!
//! This provides a quantized implementation of the llama language model architecture
//! enhanced with MemoirCache - a dual-layer memory system for efficient long-sequence processing.
//! The model implements parameter efficient quantization for reduced memory usage
//! while maintaining model quality and enabling superior long-range attention through
//! the innovative MemoirCache mechanism.
//!
//! Key characteristics:
//! - Transformer decoder architecture
//! - Support for 2/3/4/8-bit quantization
//! - Optimized memory usage through quantization
//! - Advanced MemoirCache for intelligent KV caching
//! - Configurable model sizes and parameter counts
//!
//! - 💻 [GH Link](https://github.com/facebookresearch/llama)
//! - 📝 [Paper](https://arxiv.org/abs/2302.13971)
//!
//! ![](https://raw.githubusercontent.com/huggingface/candle/main/candle-examples/examples/quantized/assets/aoc.gif)
//!

use std::collections::{HashMap, VecDeque};

use crate::quantized_nn::RmsNorm;
use candle::quantized::QTensor;
use candle::quantized::{ggml_file, gguf_file};
use candle::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Embedding, Module};
use memoffset;
pub const MAX_SEQ_LEN: usize = 8000;

// QMatMul wrapper adding some tracing.
#[derive(Debug, Clone)]
struct QMatMul {
    inner: candle::quantized::QMatMul,
    span: tracing::Span,
}

impl QMatMul {
    fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        let inner = candle::quantized::QMatMul::from_qtensor(qtensor)?;
        let span = tracing::span!(tracing::Level::TRACE, "qmatmul");
        Ok(Self { inner, span })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = self.feed_forward_w1.forward(xs)?;
        let w3 = self.feed_forward_w3.forward(xs)?;
        self.feed_forward_w2
            .forward(&(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

#[derive(Debug, Clone)]
enum MlpOrMoe {
    Mlp(Mlp),
    MoE {
        n_expert_used: usize,
        feed_forward_gate_inp: QMatMul,
        experts: Vec<Mlp>,
    },
}

impl Module for MlpOrMoe {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::MoE {
                feed_forward_gate_inp,
                experts,
                n_expert_used,
            } => {
                let (b_size, seq_len, hidden_dim) = xs.dims3()?;
                let xs = xs.reshape(((), hidden_dim))?;
                let router_logits = feed_forward_gate_inp.forward(&xs)?;
                let routing_weights = candle_nn::ops::softmax_last_dim(&router_logits)?;

                // In order to extract topk, we extract the data from the tensor and manipulate it
                // directly. Maybe we will want to use some custom ops instead at some point.
                let routing_weights = routing_weights.to_dtype(DType::F32)?.to_vec2::<f32>()?;

                // routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
                // top_x contains the row indexes to evaluate for each expert.
                let mut top_x = vec![vec![]; experts.len()];
                let mut selected_rws = vec![vec![]; experts.len()];
                for (row_idx, rw) in routing_weights.iter().enumerate() {
                    let mut dst = (0..rw.len() as u32).collect::<Vec<u32>>();
                    dst.sort_by(|&i, &j| rw[j as usize].total_cmp(&rw[i as usize]));
                    let mut sum_routing_weights = 0f32;
                    for &expert_idx in dst.iter().take(*n_expert_used) {
                        let expert_idx = expert_idx as usize;
                        let routing_weight = rw[expert_idx];
                        sum_routing_weights += routing_weight;
                        top_x[expert_idx].push(row_idx as u32);
                    }
                    for &expert_idx in dst.iter().take(*n_expert_used) {
                        let expert_idx = expert_idx as usize;
                        let routing_weight = rw[expert_idx];
                        selected_rws[expert_idx].push(routing_weight / sum_routing_weights)
                    }
                }

                // routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
                // expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

                let mut ys = xs.zeros_like()?;
                for (expert_idx, expert_layer) in experts.iter().enumerate() {
                    let top_x = &top_x[expert_idx];
                    if top_x.is_empty() {
                        continue;
                    }
                    let top_x = Tensor::new(top_x.as_slice(), xs.device())?;
                    let selected_rws =
                        Tensor::new(selected_rws[expert_idx].as_slice(), xs.device())?
                            .reshape(((), 1))?;
                    // Index the correct hidden states and compute the expert hidden state for
                    // the current expert. We need to make sure to multiply the output hidden
                    // states by `routing_weights` on the corresponding tokens (top-1 and top-2)
                    let current_state = xs.index_select(&top_x, 0)?.reshape(((), hidden_dim))?;
                    // current_hidden_states = expert_layer(current_state, routing_weights[top_x_list, idx_list, None])
                    let current_hidden_states = expert_layer.forward(&current_state)?;
                    let current_hidden_states =
                        current_hidden_states.broadcast_mul(&selected_rws)?;
                    ys = ys.index_add(&top_x, &current_hidden_states, 0)?;
                }

                let ys = ys.reshape((b_size, seq_len, hidden_dim))?;
                Ok(ys)
            }
            Self::Mlp(mlp) => mlp.forward(xs),
        }
    }
}

// MemoirCache: 双层记忆缓存系统
// 这个结构体实现了一个创新的缓存机制，模拟人类的短期记忆和长期记忆
// - memo_*: 短期记忆，存储最近的token
// - memoir_*: 长期记忆，存储重要的token
// 通过注意力分数动态地将重要token从短期记忆迁移到长期记忆
#[derive(Debug, Clone)]
#[repr(align(64))] // 64字节对齐优化内存访问性能
struct MemoirCache {
    // 短期记忆层 - 类似人类的工作记忆，存储最近处理的信息
    memoir_k: VecDeque<Tensor>,   // 长期记忆中的Key张量
    memoir_v: VecDeque<Tensor>,   // 长期记忆中的Value张量
    memo_k: VecDeque<Tensor>,     // 短期记忆中的Key张量
    memo_v: VecDeque<Tensor>,     // 短期记忆中的Value张量
    memoir_scores: VecDeque<f64>, // 长期记忆中每个token的重要性累积分数
    memo_scores: VecDeque<f64>,   // 短期记忆中每个token的重要性累积分数
    memoir_capacity: usize,       // 长期记忆的最大容量
    memo_capacity: usize,         // 短期记忆的最大容量
    num_heads: usize,             // 多头注意力的头数，用于分数计算
    head_dim: usize,              // 每个注意力头的维度
}

impl MemoirCache {
    fn print_memory_layout(&self) {
        // 获取结构体信息
        let start_addr = self as *const MemoirCache;
        let size = std::mem::size_of::<MemoirCache>();
        let end_addr = unsafe { (start_addr as *const u8).add(size) };

        println!("\n=== MemoirCache 详细内存布局 ===");
        println!("整体信息:");
        println!("起始地址: {:p}", start_addr);
        println!("结尾地址: {:p}", end_addr);
        println!("总大小: {} 字节", size);
        println!("对齐方式: {} 字节", std::mem::align_of::<MemoirCache>());

        println!("\nVecDeque 缓存信息:");
        println!(
            "memoir_k -> 容量: {}, 长度: {}",
            self.memoir_k.capacity(),
            self.memoir_k.len()
        );
        println!(
            "memoir_v -> 容量: {}, 长度: {}",
            self.memoir_v.capacity(),
            self.memoir_v.len()
        );
        println!(
            "memo_k -> 容量: {}, 长度: {}",
            self.memo_k.capacity(),
            self.memo_k.len()
        );
        println!(
            "memo_v -> 容量: {}, 长度: {}",
            self.memo_v.capacity(),
            self.memo_v.len()
        );

        println!("\n分数缓存信息:");
        println!(
            "memoir_scores -> 容量: {}, 长度: {}",
            self.memoir_scores.capacity(),
            self.memoir_scores.len()
        );
        println!(
            "memo_scores -> 容量: {}, 长度: {}",
            self.memo_scores.capacity(),
            self.memo_scores.len()
        );

        println!("\n配置参数:");
        println!("Memoir容量: {}", self.memoir_capacity);
        println!("Memo容量: {}", self.memo_capacity);
        println!("注意力头数: {}", self.num_heads);

        // 打印每个字段的偏移量
        println!("\n字段偏移量:");
        println!(
            "memoir_k offset: {}",
            memoffset::offset_of!(MemoirCache, memoir_k)
        );
        println!(
            "memoir_v offset: {}",
            memoffset::offset_of!(MemoirCache, memoir_v)
        );
        println!(
            "memo_k offset: {}",
            memoffset::offset_of!(MemoirCache, memo_k)
        );
        println!(
            "memo_v offset: {}",
            memoffset::offset_of!(MemoirCache, memo_v)
        );
        println!(
            "memoir_scores offset: {}",
            memoffset::offset_of!(MemoirCache, memoir_scores)
        );
        println!(
            "memo_scores offset: {}",
            memoffset::offset_of!(MemoirCache, memo_scores)
        );
        println!(
            "memoir_capacity offset: {}",
            memoffset::offset_of!(MemoirCache, memoir_capacity)
        );
        println!(
            "memo_capacity offset: {}",
            memoffset::offset_of!(MemoirCache, memo_capacity)
        );
        println!(
            "num_heads offset: {}",
            memoffset::offset_of!(MemoirCache, num_heads)
        );
    }
    // 创建新的MemoirCache实例
    // total_capacity: 总的缓存容量
    // num_heads: 注意力头数
    // head_dim: 每个头的维度
    fn new(total_capacity: usize, num_heads: usize, head_dim: usize) -> Self {
        // 智能的容量分配策略：长期记忆占2/14，短期记忆占12/14
        // 这个比例经过精心设计，确保既能保存重要的远程信息，又能高效处理近期信息
        let memoir_capacity = 2 * total_capacity / 14;
        let memo_capacity = 12 * total_capacity / 14;

        Self {
            memoir_k: VecDeque::with_capacity(memoir_capacity),
            memoir_v: VecDeque::with_capacity(memoir_capacity),
            memo_k: VecDeque::with_capacity(memo_capacity),
            memo_v: VecDeque::with_capacity(memo_capacity),
            memoir_scores: VecDeque::with_capacity(memoir_capacity),
            memo_scores: VecDeque::with_capacity(memo_capacity),
            memoir_capacity,
            memo_capacity,
            num_heads,
            head_dim,
        }
    }

    // 重要性分数更新算法 - 这是MemoirCache的核心智能
    // 通过计算新token(query)对所有缓存token的注意力强度来更新重要性分数
    // 被频繁关注的token将获得更高的分数，从而更有可能被保留在长期记忆中
    fn update_importance_scores(&mut self, query: &Tensor) -> Result<()> {
        // 注意力缩放因子，遵循标准的scaled dot-product attention
        let scale = 1f64 / f64::sqrt(self.head_dim as f64);

        // 更新长期记忆(memoir)中所有token的重要性分数
        if !self.memoir_k.is_empty() {
            for (cached_k, score) in self.memoir_k.iter().zip(self.memoir_scores.iter_mut()) {
                // 计算query与cached key的注意力权重
                let attn_weights = (query.matmul(&cached_k.transpose(2, 3)?)? * scale)?;
                let attn_probs = candle_nn::ops::softmax(&attn_weights, 1)?;

                // 计算多头注意力的平均分数
                let sum_result = attn_probs.sum_all()?;
                let scalar_result = sum_result.to_scalar::<f32>()? as f64;
                let avg_score = scalar_result / self.num_heads as f64;

                // 累积更新重要性分数 - 这是关键：分数会不断累积
                *score += avg_score;
            }
        }

        // 更新短期记忆(memo)中所有token的重要性分数
        if !self.memo_k.is_empty() {
            for (cached_k, score) in self.memo_k.iter().zip(self.memo_scores.iter_mut()) {
                // 同样的注意力计算过程
                let attn_weights = (query.matmul(&cached_k.transpose(2, 3)?)? * scale)?;
                let attn_probs = candle_nn::ops::softmax(&attn_weights, 1)?;

                let sum_result = attn_probs.sum_all()?;
                let scalar_result = sum_result.to_scalar::<f32>()? as f64;
                let avg_score = scalar_result / self.num_heads as f64;

                // 累积更新分数
                *score += avg_score;
            }
        }

        Ok(())
    }

    // 尝试将token添加到长期记忆的策略函数
    // 这个函数实现了"晋升"机制：只有足够重要的token才能进入长期记忆
    fn try_add_to_memoir(&mut self, old_k: Tensor, old_v: Tensor, old_score: f64) -> Result<()> {
        if self.memoir_k.len() < self.memoir_capacity {
            // 长期记忆未满，直接添加到末尾
            self.replace(self.memoir_k.len(), old_k, old_v, old_score);
        } else {
            // 长期记忆已满，需要竞争机制
            if let Some(min_idx) = self.find_least_important_token_index() {
                if old_score > self.memoir_scores[min_idx] {
                    // 只有当候选token的分数高于长期记忆中最低分时才替换
                    // 这确保了长期记忆始终保持最高质量的token
                    self.replace(min_idx, old_k, old_v, old_score);
                }
                // 如果分数不够高，token将被丢弃 - 这是自然淘汰
            }
        }
        Ok(())
    }

    // 在指定位置执行添加或替换token的操作
    fn replace(&mut self, idx: usize, old_k: Tensor, old_v: Tensor, old_score: f64) {
        if idx == self.memoir_k.len() {
            // 添加到末尾（长期记忆未满的情况）
            self.memoir_k.push_back(old_k);
            self.memoir_v.push_back(old_v);
            self.memoir_scores.push_back(old_score);
        } else {
            // 替换指定位置的token（竞争替换的情况）
            self.memoir_k[idx] = old_k;
            self.memoir_v[idx] = old_v;
            self.memoir_scores[idx] = old_score;
        }
    }

    // 主要的插入函数 - 整个缓存系统的核心逻辑
    // 这个函数协调了分数更新、短期记忆管理和长期记忆迁移的整个流程
    fn insert(&mut self, query: &Tensor, k: Tensor, v: Tensor) -> Result<()> {
        // 第一步：更新所有现有token的注意力分数
        // 这确保了每个token的重要性都得到了最新的评估
        let _ = self.update_importance_scores(&query);

        if self.memo_k.len() < self.memo_capacity {
            // 短期记忆未满，新token直接进入
            self.memo_k.push_back(k);
            self.memo_v.push_back(v);
            self.memo_scores.push_back(0.0); // 新token的初始分数为0
        } else {
            // 短期记忆已满，需要执行"挤出"操作
            let (old_k, old_v, old_score) = {
                // 移除最老的token（FIFO原则）
                let k = self.memo_k.pop_front().unwrap();
                let v = self.memo_v.pop_front().unwrap();
                let score = self.memo_scores.pop_front().unwrap();
                (k, v, score)
            };

            // 新token进入短期记忆
            self.memo_k.push_back(k);
            self.memo_v.push_back(v);
            self.memo_scores.push_back(0.0);

            // 尝试将被挤出的老token"晋升"到长期记忆
            // 这是整个系统最精妙的部分：不是简单丢弃，而是给它一个进入长期记忆的机会
            self.try_add_to_memoir(old_k, old_v, old_score)?;
        }
        Ok(())
    }

    // 查找长期记忆中重要性分数最低的token索引
    // 这用于替换策略：当长期记忆满了时，分数最低的token会被新的高分token替换
    fn find_least_important_token_index(&self) -> Option<usize> {
        self.memoir_scores
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
    }

    // 获取所有缓存token的组合视图
    // 这个函数将长期记忆和短期记忆中的所有token组合成完整的Key-Value对
    // 供注意力计算使用
    fn combine_cached_tokens(&self) -> Result<(Tensor, Tensor)> {
        let total_len = self.memoir_k.len() + self.memo_k.len();

        // 预分配容量以提高性能
        let mut all_k: Vec<&Tensor> = Vec::with_capacity(total_len);
        let mut all_v: Vec<&Tensor> = Vec::with_capacity(total_len);

        // 先添加长期记忆的token（保持一致的顺序）
        // 这个顺序很重要：长期记忆的token通常代表更重要的上下文信息
        all_k.extend(self.memoir_k.iter());
        all_v.extend(self.memoir_v.iter());

        // 再添加短期记忆的token
        all_k.extend(self.memo_k.iter());
        all_v.extend(self.memo_v.iter());

        // 在序列长度维度（维度2）上拼接所有tensor
        let key_states = Tensor::cat(&all_k, 2)?;
        let value_states = Tensor::cat(&all_v, 2)?;

        Ok((key_states, value_states))
    }
    // !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    fn printMemoK(&self) {
        let ptr1 = self.memo_k.as_slices().0.as_ptr();
        let len = self.memo_k.len();
        let cap = self.memo_k.capacity();

        // 计算结尾指针 = 起始指针 + 长度
        let end_ptr = unsafe { ptr1.add(len) };

        println!("VecDeque memo_k内存信息:");
        println!("起始地址: {:p}", ptr1);
        println!("结尾地址: {:p}", end_ptr);
        println!("长度: {}", len);
        println!("容量: {}", cap);
    }
    fn printMemoV(&self) {
        // !!!!!!!!!!!!!!!
        let ptr1 = self.memo_v.as_slices().0.as_ptr();

        let len = self.memo_v.len();
        let cap = self.memo_v.capacity();

        // 计算结尾指针 = 起始指针 + 长度
        let end_ptr = unsafe { ptr1.add(len) };

        println!("VecDeque memo_v内存信息:");
        println!("起始地址: {:p}", ptr1);
        println!("结尾地址: {:p}", end_ptr);
        println!("长度: {}", len);
        println!("容量: {}", cap);
        // !!!!!!!!!!!!!!!!!!
    }
    fn printMemoirK(&self) {
        // !!!!!!!!!!!!!!!
        let ptr1 = self.memoir_k.as_slices().0.as_ptr();

        let len = self.memoir_k.len();
        let cap = self.memoir_k.capacity();

        // 计算结尾指针 = 起始指针 + 长度
        let end_ptr = unsafe { ptr1.add(len) };

        println!("VecDeque memoir_k内存信息:");
        println!("起始地址: {:p}", ptr1);
        println!("结尾地址: {:p}", end_ptr);
        println!("长度: {}", len);
        println!("容量: {}", cap);
        // !!!!!!!!!!!!!!!!!!
    }
    fn printMemoirV(&self) {
        // !!!!!!!!!!!!!!!
        let ptr1 = self.memoir_v.as_slices().0.as_ptr();

        let len = self.memoir_v.len();
        let cap = self.memoir_v.capacity();

        // 计算结尾指针 = 起始指针 + 长度
        let end_ptr = unsafe { ptr1.add(len) };

        println!("VecDeque memoir_v内存信息:");
        println!("起始地址: {:p}", ptr1);
        println!("结尾地址: {:p}", end_ptr);
        println!("长度: {}", len);
        println!("容量: {}", cap);
        // !!!!!!!!!!!!!!!!!!
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    mlp_or_moe: MlpOrMoe,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    // 关键修改：将简单的KV缓存替换为智能的MemoirCache系统
    // 这是整个改进方案的核心：用双层记忆系统替代原有的简单缓存
    kv_cache: Option<MemoirCache>,
    span_attn: tracing::Span,
    span_rot: tracing::Span,
    span_mlp: tracing::Span,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

impl LayerWeights {
    fn apply_rotary_emb(&self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let _enter = self.span_rot.enter();
        let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        // The call to contiguous below is only necessary when processing the prompt.
        // When the seq_len is 1 in the inference loop, this is a no-op.
        candle_nn::rotary_emb::rope_i(&x.contiguous()?, &cos, &sin)
    }

    // 前向注意力计算 - 集成了MemoirCache的智能缓存机制
    // 这个函数是整个注意力系统的核心，现在它具备了长序列处理的超强能力
    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, n_embd) = x.dims3()?;

        // 标准的注意力投影：Query, Key, Value
        let q = self.attention_wq.forward(x)?;
        let k = self.attention_wk.forward(x)?;
        let v = self.attention_wv.forward(x)?;

        // 将投影结果重塑为多头注意力格式
        let query_states = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let key_states = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let value_states = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            // 确保内存连续性，优化后续计算性能
            .contiguous()?;

        // 应用旋转位置编码（RoPE）
        let query_states = self.apply_rotary_emb(&query_states, index_pos)?;
        let key_states = self.apply_rotary_emb(&key_states, index_pos)?;

        // MemoirCache集成的核心逻辑
        // 这里是整个系统最重要的改进：用智能缓存替代简单缓存
        let (key_states, value_states) = match &mut self.kv_cache {
            None => {
                // 首次使用，创建新的MemoirCache实例
                // total_capacity硬编码为35，这是一个经过调优的值
                let mut cache = MemoirCache::new(35, self.n_head, self.head_dim);

                // 将当前的KV对插入到缓存中
                // 注意：这里query_states用于重要性分数计算
                cache.insert(&query_states, key_states.clone(), value_states.clone())?;

                cache.printMemoK();
                cache.printMemoV();
                cache.printMemoirK();
                cache.printMemoirV();
                println!("\n************************************");
                cache.print_memory_layout();
                println!("\n************************************");

                self.kv_cache = Some(cache);

                // 第一次处理时，直接使用当前的KV
                (key_states, value_states)
            }
            Some(cache) => {
                // 已有缓存，执行智能插入操作
                // 这一步会：
                // 1. 更新所有缓存token的重要性分数
                // 2. 将新token加入短期记忆
                // 3. 如果需要，执行长期记忆的迁移和竞争
                cache.insert(&query_states, key_states, value_states)?;
                // !!!!!!!!!!!!!!!!!
                cache.printMemoK();
                cache.printMemoV();
                cache.printMemoirK();
                cache.printMemoirV();
                println!("\n************************************");
                cache.print_memory_layout();
                println!("\n************************************");
                // !!!!!!!!!!!!!!!!!
                // 获取组合后的完整KV缓存（长期记忆 + 短期记忆）
                cache.combine_cached_tokens()?
            }
        };

        // 处理多查询注意力（MQA）的Key和Value重复
        // 这确保了与不同注意力头配置的兼容性
        let key_states = if self.n_head != self.n_kv_head {
            crate::utils::repeat_kv(key_states, self.n_head / self.n_kv_head)?
        } else {
            key_states
        };

        let value_states = if self.n_head != self.n_kv_head {
            crate::utils::repeat_kv(value_states, self.n_head / self.n_kv_head)?.contiguous()?
        } else {
            value_states.contiguous()?
        };

        // 执行注意力计算
        // 现在这个计算使用的是经过智能筛选的KV缓存，
        // 既包含了最近的信息，也保留了最重要的历史信息
        let y = if query_states.device().is_metal() && seq_len == 1 {
            // 对于Metal设备的优化路径
            candle_nn::ops::sdpa(
                &query_states,
                &key_states,
                &value_states,
                1. / (self.head_dim as f32).sqrt(),
                1.,
            )?
        } else {
            // 标准的注意力计算路径
            let att = (query_states.matmul(&key_states.t()?)? / (self.head_dim as f64).sqrt())?;
            let att = match mask {
                None => att,
                Some(mask) => {
                    let mask = mask.broadcast_as(att.shape())?;
                    masked_fill(&att, &mask, &self.neg_inf)?
                }
            };
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            // Convert to contiguous as matmul doesn't support strided vs for now.
            att.matmul(&value_states.contiguous()?)?
        };

        // 重塑输出并应用输出投影
        let y = y.transpose(1, 2)?.reshape(&[b_sz, seq_len, n_embd])?;
        let y = self.attention_wo.forward(&y)?;
        Ok(y)
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    tok_embeddings: Embedding,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    masks: HashMap<usize, Tensor>,
    span: tracing::Span,
    span_output: tracing::Span,
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((MAX_SEQ_LEN, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}

impl ModelWeights {
    pub fn from_ggml(mut ct: ggml_file::Content, gqa: usize) -> Result<Self> {
        let head_dim = (ct.hparams.n_embd / ct.hparams.n_head) as usize;
        let (cos, sin) = precomput_freqs_cis(head_dim, 10000., &ct.device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &ct.device)?;
        let tok_embeddings = ct.remove("tok_embeddings.weight")?;
        let tok_embeddings = tok_embeddings.dequantize(&ct.device)?;
        let norm = RmsNorm::from_qtensor(ct.remove("norm.weight")?, 1e-5)?;
        let output = ct.remove("output.weight")?;
        let mut layers = Vec::with_capacity(ct.hparams.n_layer as usize);
        for layer_idx in 0..ct.hparams.n_layer {
            let prefix = format!("layers.{layer_idx}");
            let attention_wq = ct.remove(&format!("{prefix}.attention.wq.weight"))?;
            let attention_wk = ct.remove(&format!("{prefix}.attention.wk.weight"))?;
            let attention_wv = ct.remove(&format!("{prefix}.attention.wv.weight"))?;
            let attention_wo = ct.remove(&format!("{prefix}.attention.wo.weight"))?;
            let mlp_or_moe = {
                let feed_forward_w1 = ct.remove(&format!("{prefix}.feed_forward.w1.weight"))?;
                let feed_forward_w2 = ct.remove(&format!("{prefix}.feed_forward.w2.weight"))?;
                let feed_forward_w3 = ct.remove(&format!("{prefix}.feed_forward.w3.weight"))?;
                MlpOrMoe::Mlp(Mlp {
                    feed_forward_w1: QMatMul::from_qtensor(feed_forward_w1)?,
                    feed_forward_w2: QMatMul::from_qtensor(feed_forward_w2)?,
                    feed_forward_w3: QMatMul::from_qtensor(feed_forward_w3)?,
                })
            };
            let attention_norm = ct.remove(&format!("{prefix}.attention_norm.weight"))?;
            let ffn_norm = ct.remove(&format!("{prefix}.ffn_norm.weight"))?;
            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");
            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk: QMatMul::from_qtensor(attention_wk)?,
                attention_wv: QMatMul::from_qtensor(attention_wv)?,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, 1e-5)?,
                mlp_or_moe,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, 1e-5)?,
                n_head: ct.hparams.n_head as usize,
                n_kv_head: ct.hparams.n_head as usize / gqa,
                head_dim: (ct.hparams.n_embd / ct.hparams.n_head) as usize,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                // 初始化时MemoirCache为空，将在首次使用时创建
                kv_cache: None,
                span_attn,
                span_rot,
                span_mlp,
            })
        }
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, ct.hparams.n_embd as usize),
            layers,
            norm,
            output: QMatMul::from_qtensor(output)?,
            masks: HashMap::new(),
            span,
            span_output,
        })
    }

    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let md_get = |s: &str| match ct.metadata.get(s) {
            None => candle::bail!("cannot find {s} in metadata"),
            Some(v) => Ok(v),
        };

        // Parameter extraction from metadata.
        let n_expert = md_get("llama.expert_count")
            .and_then(|v| v.to_u32())
            .unwrap_or(0) as usize;
        let n_expert_used = md_get("llama.expert_used_count")
            .and_then(|v| v.to_u32())
            .unwrap_or(0) as usize;
        let head_count = md_get("llama.attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("llama.attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("llama.block_count")?.to_u32()? as usize;
        let embedding_length = md_get("llama.embedding_length")?.to_u32()? as usize;
        let rope_dim = md_get("llama.rope.dimension_count")?.to_u32()? as usize;
        // Strangely this value is generally 1e-6 in GGUF file but used to be 1e-5 by default.
        let rms_norm_eps = md_get("llama.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;

        let rope_freq_base = md_get("llama.rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(10000f32);
        let (cos, sin) = precomput_freqs_cis(rope_dim, rope_freq_base, device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        let tok_embeddings_q = ct.tensor(reader, "token_embd.weight", device)?;
        let tok_embeddings = tok_embeddings_q.dequantize(device)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(tensor) => tensor,
            Err(_) => tok_embeddings_q,
        };
        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let attention_wq = ct.tensor(reader, &format!("{prefix}.attn_q.weight"), device)?;
            let attention_wk = ct.tensor(reader, &format!("{prefix}.attn_k.weight"), device)?;
            let attention_wv = ct.tensor(reader, &format!("{prefix}.attn_v.weight"), device)?;
            let attention_wo =
                ct.tensor(reader, &format!("{prefix}.attn_output.weight"), device)?;
            let mlp_or_moe = if n_expert <= 1 {
                let feed_forward_w1 =
                    ct.tensor(reader, &format!("{prefix}.ffn_gate.weight"), device)?;
                let feed_forward_w2 =
                    ct.tensor(reader, &format!("{prefix}.ffn_down.weight"), device)?;
                let feed_forward_w3 =
                    ct.tensor(reader, &format!("{prefix}.ffn_up.weight"), device)?;
                MlpOrMoe::Mlp(Mlp {
                    feed_forward_w1: QMatMul::from_qtensor(feed_forward_w1)?,
                    feed_forward_w2: QMatMul::from_qtensor(feed_forward_w2)?,
                    feed_forward_w3: QMatMul::from_qtensor(feed_forward_w3)?,
                })
            } else {
                let feed_forward_gate_inp =
                    ct.tensor(reader, &format!("{prefix}.ffn_gate_inp.weight"), device)?;
                let mut experts = Vec::with_capacity(n_expert);
                for i in 0..n_expert {
                    let feed_forward_w1 =
                        ct.tensor(reader, &format!("{prefix}.ffn_gate.{i}.weight"), device)?;
                    let feed_forward_w2 =
                        ct.tensor(reader, &format!("{prefix}.ffn_down.{i}.weight"), device)?;
                    let feed_forward_w3 =
                        ct.tensor(reader, &format!("{prefix}.ffn_up.{i}.weight"), device)?;
                    experts.push(Mlp {
                        feed_forward_w1: QMatMul::from_qtensor(feed_forward_w1)?,
                        feed_forward_w2: QMatMul::from_qtensor(feed_forward_w2)?,
                        feed_forward_w3: QMatMul::from_qtensor(feed_forward_w3)?,
                    })
                }
                MlpOrMoe::MoE {
                    n_expert_used,
                    feed_forward_gate_inp: QMatMul::from_qtensor(feed_forward_gate_inp)?,
                    experts,
                }
            };
            let attention_norm =
                ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?;
            let ffn_norm = ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?;
            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_rot = tracing::span!(tracing::Level::TRACE, "attn-rot");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");
            layers.push(LayerWeights {
                attention_wq: QMatMul::from_qtensor(attention_wq)?,
                attention_wk: QMatMul::from_qtensor(attention_wk)?,
                attention_wv: QMatMul::from_qtensor(attention_wv)?,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_norm: RmsNorm::from_qtensor(attention_norm, rms_norm_eps)?,
                mlp_or_moe,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, rms_norm_eps)?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim: embedding_length / head_count,
                cos: cos.clone(),
                sin: sin.clone(),
                neg_inf: neg_inf.clone(),
                // 初始化时MemoirCache为空，将在首次使用时创建
                kv_cache: None,
                span_attn,
                span_rot,
                span_mlp,
            })
        }
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            layers,
            norm,
            output: QMatMul::from_qtensor(output)?,
            masks: HashMap::new(),
            span,
            span_output,
        })
    }

    fn mask(&mut self, t: usize, device: &Device) -> Result<Tensor> {
        if let Some(mask) = self.masks.get(&t) {
            Ok(mask.clone())
        } else {
            let mask: Vec<_> = (0..t)
                .flat_map(|i| (0..t).map(move |j| u8::from(j > i)))
                .collect();
            let mask = Tensor::from_slice(&mask, (t, t), device)?;
            self.masks.insert(t, mask.clone());
            Ok(mask)
        }
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len) = x.dims2()?;
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, x.device())?)
        };
        let _enter = self.span.enter();
        let mut layer_in = self.tok_embeddings.forward(x)?;

        // 遍历所有层，每一层都配备了MemoirCache智能缓存系统
        for layer in self.layers.iter_mut() {
            let x = layer_in;
            let residual = &x;
            let x = layer.attention_norm.forward(&x)?;

            // 这里是关键：每个注意力层现在都使用MemoirCache
            // 这意味着模型在每一层都能智能地利用长期和短期记忆
            let attn = layer.forward_attn(&x, mask.as_ref(), index_pos)?;
            let x = (attn + residual)?;

            // MLP部分保持不变
            let _enter = layer.span_mlp.enter();
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp_or_moe.forward(&x)?;
            let x = (x + residual)?;
            layer_in = x
        }
        let x = self.norm.forward(&layer_in)?;
        let x = x.i((.., seq_len - 1, ..))?;
        let _enter = self.span_output.enter();
        self.output.forward(&x)
    }
}
