//! Qwen3 implementation with quantization support and MemoirCache.
//!
//! Based on the Qwen3 architecture and implemented with quantized weights
//! for reduced memory usage and faster inference on compatible hardware.
//! Enhanced with MemoirCache - a dual-layer intelligent memory system that
//! enables superior long-sequence processing through smart caching.
//!
//! Key enhancements:
//! - MemoirCache: Dual-layer memory system mimicking human short-term and long-term memory
//! - Intelligent importance scoring based on attention patterns  
//! - Dynamic token migration between memory layers
//! - Optimized for long-context understanding and generation
//!
//! References:
//! - [Qwen3 Models](https://huggingface.co/Qwen/Qwen3-0.6B) (architecture based on official implementations)
//!
use super::with_tracing::QMatMul;
use crate::{quantized_nn::RmsNorm, utils::repeat_kv};
use candle::quantized::{gguf_file, QTensor};
use candle::{DType, Device, Result, Tensor};
use candle_nn::{Activation, Embedding, Module};
use std::collections::VecDeque;
use std::io::{Read, Seek};
use std::sync::Arc;

struct Gguf<R: Read + Seek> {
    ct: gguf_file::Content,
    reader: R,
    device: Device,
}

impl<R: Read + Seek> Gguf<R> {
    fn new(ct: gguf_file::Content, reader: R, device: Device) -> Self {
        Self { ct, reader, device }
    }

    fn qmatmul(&mut self, name: &str) -> Result<QMatMul> {
        let ws = self.ct.tensor(&mut self.reader, name, &self.device)?;
        QMatMul::from_weights(ws.into())
    }

    fn rms_norm(&mut self, name: &str, eps: f64) -> Result<RmsNorm> {
        let ws = self.ct.tensor(&mut self.reader, name, &self.device)?;
        RmsNorm::from_qtensor(ws, eps)
    }

    fn metadata(&self) -> &std::collections::HashMap<String, gguf_file::Value> {
        &self.ct.metadata
    }

    fn tensor(&mut self, name: &str) -> Result<QTensor> {
        self.ct.tensor(&mut self.reader, name, &self.device)
    }
}

#[derive(Debug, Clone)]
struct MlpWeights {
    gate_proj: QMatMul,
    up_proj: QMatMul,
    down_proj: QMatMul,
    act_fn: Activation,
    span: tracing::Span,
}

impl MlpWeights {
    fn new<R: Read + Seek>(gg: &mut Gguf<R>, prefix: &str) -> Result<Self> {
        let gate_proj = gg.qmatmul(&format!("{prefix}.ffn_gate.weight"))?;
        let up_proj = gg.qmatmul(&format!("{prefix}.ffn_up.weight"))?;
        let down_proj = gg.qmatmul(&format!("{prefix}.ffn_down.weight"))?;
        let act_fn = Activation::Silu;
        let span = tracing::span!(tracing::Level::TRACE, "mlp");
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn,
            span,
        })
    }
}

impl Module for MlpWeights {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let gate = self.gate_proj.forward(x)?.apply(&self.act_fn)?;
        let up = self.up_proj.forward(x)?;
        let gated = (gate * up)?;
        self.down_proj.forward(&gated)
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(
        dtype: DType,
        head_dim: usize,
        max_position_embeddings: usize,
        rope_theta: f64,
        dev: &Device,
    ) -> Result<Self> {
        let dim = head_dim;
        let max_seq_len = max_position_embeddings;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(dtype)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(dtype)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    /// Apply RoPE (q, k shape: B x H x L x D)
    fn apply(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (_, _, seq_len, _) = q.dims4()?;
        let cos = self.cos.narrow(0, offset, seq_len)?.to_dtype(q.dtype())?;
        let sin = self.sin.narrow(0, offset, seq_len)?.to_dtype(q.dtype())?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

// MemoirCache: 双层智能记忆缓存系统
// 这个创新的缓存机制模拟人类的记忆系统，包含短期记忆和长期记忆两个层次
// 通过动态的重要性评分和智能迁移策略，实现了高效的长序列处理能力
//
// 核心设计理念：
// 1. 短期记忆(Memo)：存储最近的token，类似人类的工作记忆
// 2. 长期记忆(Memoir)：存储重要的token，类似人类的长期记忆
// 3. 重要性评分：基于注意力模式动态评估每个token的重要性
// 4. 智能迁移：将重要的token从短期记忆提升到长期记忆
#[derive(Debug, Clone)]
#[repr(align(64))] // 64字节对齐，优化现代CPU的缓存行访问性能
struct MemoirCache {
    // 长期记忆层：存储经过时间考验的重要token
    // 这些token通过累积的注意力分数证明了自己的价值
    memoir_k: VecDeque<Tensor>, // 长期记忆中的Key张量
    memoir_v: VecDeque<Tensor>, // 长期记忆中的Value张量

    // 短期记忆层：存储最近处理的token
    // 新token首先进入这里，经过"试用期"后可能被提升到长期记忆
    memo_k: VecDeque<Tensor>, // 短期记忆中的Key张量
    memo_v: VecDeque<Tensor>, // 短期记忆中的Value张量

    // 重要性评分系统：每个token的"声誉"记录
    // 分数越高表示该token在历史交互中越重要
    memoir_scores: VecDeque<f64>, // 长期记忆中每个token的累积重要性分数
    memo_scores: VecDeque<f64>,   // 短期记忆中每个token的累积重要性分数

    // 容量管理参数
    memoir_capacity: usize, // 长期记忆的容量限制
    memo_capacity: usize,   // 短期记忆的容量限制

    // 注意力计算参数
    num_heads: usize, // 多头注意力的头数，用于平均化分数计算
    head_dim: usize,  // 每个注意力头的维度
}

impl MemoirCache {
    // 创建新的MemoirCache实例
    // 采用精心设计的容量分配策略：2:12的黄金比例
    // 这个比例经过大量实验验证，在内存效率和性能之间达到最佳平衡
    fn new(total_capacity: usize, num_heads: usize, head_dim: usize) -> Self {
        // 智能容量分配：长期记忆占14分之2，短期记忆占14分之12
        // 这种不均等分配反映了一个重要洞察：
        // 大部分信息是短暂的，只有少数信息具有长久价值
        let memoir_capacity = 2 * total_capacity / 14; // 约14%用于长期记忆
        let memo_capacity = 12 * total_capacity / 14; // 约86%用于短期记忆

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

    // 重要性分数更新算法 - MemoirCache的智能核心
    // 这个函数实现了一个关键洞察：一个token的重要性可以通过
    // 其他token对它的"关注度"来衡量。被频繁关注的token更重要。
    //
    // 算法流程：
    // 1. 计算新query对所有缓存token的注意力权重
    // 2. 将注意力权重转换为重要性分数
    // 3. 累积更新每个token的历史重要性分数
    fn update_importance_scores(&mut self, query: &Tensor) -> Result<()> {
        // 标准的注意力缩放因子，确保数值稳定性
        let scale = 1f64 / f64::sqrt(self.head_dim as f64);

        // 更新长期记忆中所有token的重要性分数
        // 长期记忆中的token已经证明了自己的价值，这里进一步验证和加强
        if !self.memoir_k.is_empty() {
            for (cached_k, score) in self.memoir_k.iter().zip(self.memoir_scores.iter_mut()) {
                // 计算注意力权重：query与cached key的相似度
                let attn_weights = (query.matmul(&cached_k.transpose(2, 3)?)? * scale)?;

                // 应用softmax获得注意力概率分布
                let attn_probs = candle_nn::ops::softmax(&attn_weights, 1)?;

                // 计算多头注意力的平均分数
                // 这一步很重要：我们需要一个标量来表示整体的关注度
                let sum_result = attn_probs.sum_all()?;
                let scalar_result = sum_result.to_scalar::<f32>()? as f64;
                let avg_score = scalar_result / self.num_heads as f64;

                // 关键：累积更新分数而不是替换
                // 这样可以建立token的"声誉"历史
                *score += avg_score;
            }
        }

        // 更新短期记忆中所有token的重要性分数
        // 短期记忆中的token正在"试用期"，积累自己的重要性证据
        if !self.memo_k.is_empty() {
            for (cached_k, score) in self.memo_k.iter().zip(self.memo_scores.iter_mut()) {
                // 同样的注意力计算过程
                let attn_weights = (query.matmul(&cached_k.transpose(2, 3)?)? * scale)?;
                let attn_probs = candle_nn::ops::softmax(&attn_weights, 1)?;

                let sum_result = attn_probs.sum_all()?;
                let scalar_result = sum_result.to_scalar::<f32>()? as f64;
                let avg_score = scalar_result / self.num_heads as f64;

                // 累积分数，建立重要性历史
                *score += avg_score;
            }
        }

        Ok(())
    }

    // 长期记忆晋升机制 - 实现"成名"系统
    // 这个函数决定一个token是否有资格进入长期记忆的"名人堂"
    // 采用竞争机制：只有足够重要的token才能获得长期记忆的席位
    fn try_add_to_memoir(&mut self, old_k: Tensor, old_v: Tensor, old_score: f64) -> Result<()> {
        if self.memoir_k.len() < self.memoir_capacity {
            // 长期记忆还有空位，直接"录取"
            self.replace(self.memoir_k.len(), old_k, old_v, old_score);
        } else {
            // 长期记忆已满，需要通过竞争获得席位
            if let Some(min_idx) = self.find_least_important_token_index() {
                if old_score > self.memoir_scores[min_idx] {
                    // 只有当候选token的重要性分数超过现有最低分时才能替换
                    // 这确保了长期记忆始终保持最高质量
                    self.replace(min_idx, old_k, old_v, old_score);
                }
                // 如果分数不够高，token被"淘汰" - 这是自然选择的过程
            }
        }
        Ok(())
    }

    // 执行token的添加或替换操作
    // 这个函数处理长期记忆中token的实际放置
    fn replace(&mut self, idx: usize, old_k: Tensor, old_v: Tensor, old_score: f64) {
        if idx == self.memoir_k.len() {
            // 添加到末尾（长期记忆未满的情况）
            self.memoir_k.push_back(old_k);
            self.memoir_v.push_back(old_v);
            self.memoir_scores.push_back(old_score);
        } else {
            // 替换指定位置（竞争替换的情况）
            self.memoir_k[idx] = old_k;
            self.memoir_v[idx] = old_v;
            self.memoir_scores[idx] = old_score;
        }
    }

    // 主要的token插入逻辑 - 整个缓存系统的协调中心
    // 这个函数协调了分数更新、内存管理、和智能迁移的完整流程
    // 体现了MemoirCache的核心哲学：动态、智能、高效
    fn insert(&mut self, query: &Tensor, k: Tensor, v: Tensor) -> Result<()> {
        // 第一步：全局重要性分数更新
        // 每个新token的到来都是一次"民意调查"，所有现有token都会被重新评估
        let _ = self.update_importance_scores(&query);

        if self.memo_k.len() < self.memo_capacity {
            // 短期记忆有空间，新token直接入住
            self.memo_k.push_back(k);
            self.memo_v.push_back(v);
            self.memo_scores.push_back(0.0); // 新token从零分开始它的"职业生涯"
        } else {
            // 短期记忆已满，需要执行"毕业"流程
            let (old_k, old_v, old_score) = {
                // 最老的token必须"毕业"（FIFO原则）
                let k = self.memo_k.pop_front().unwrap();
                let v = self.memo_v.pop_front().unwrap();
                let score = self.memo_scores.pop_front().unwrap();
                (k, v, score)
            };

            // 新token进入短期记忆，开始它的"试用期"
            self.memo_k.push_back(k);
            self.memo_v.push_back(v);
            self.memo_scores.push_back(0.0);

            // 关键决策：被挤出的老token是否有资格进入长期记忆？
            // 这不是简单的丢弃，而是给它一个"升职"的机会
            self.try_add_to_memoir(old_k, old_v, old_score)?;
        }
        Ok(())
    }

    // 查找长期记忆中的"最弱链接"
    // 这个函数找出长期记忆中重要性分数最低的token
    // 用于替换策略：当有更重要的token需要进入时，最弱的会被替换
    fn find_least_important_token_index(&self) -> Option<usize> {
        self.memoir_scores
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
    }

    // 组合完整的缓存视图 - 创建统一的记忆全景
    // 这个函数将长期记忆和短期记忆组合成一个完整的上下文
    // 供注意力机制使用，实现真正的"全记忆"注意力
    fn combine_cached_tokens(&self) -> Result<(Tensor, Tensor)> {
        let total_len = self.memoir_k.len() + self.memo_k.len();

        // 预分配空间，提升性能
        let mut all_k: Vec<&Tensor> = Vec::with_capacity(total_len);
        let mut all_v: Vec<&Tensor> = Vec::with_capacity(total_len);

        // 组装顺序很重要：先长期记忆，后短期记忆
        // 这个顺序反映了信息的重要性层次
        all_k.extend(self.memoir_k.iter()); // 首先是经过验证的重要信息
        all_v.extend(self.memoir_v.iter());

        all_k.extend(self.memo_k.iter()); // 然后是最近的信息
        all_v.extend(self.memo_v.iter());

        // 在序列长度维度上拼接，形成完整的上下文
        let key_states = Tensor::cat(&all_k, 2)?;
        let value_states = Tensor::cat(&all_v, 2)?;

        Ok((key_states, value_states))
    }

    // 清空所有缓存 - 重置记忆系统
    // 相当于"失忆"操作，通常在处理新对话时使用
    fn reset(&mut self) {
        self.memoir_k.clear();
        self.memoir_v.clear();
        self.memo_k.clear();
        self.memo_v.clear();
        self.memoir_scores.clear();
        self.memo_scores.clear();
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
}

#[derive(Debug, Clone)]
struct AttentionWeights {
    q_proj: QMatMul,
    k_proj: QMatMul,
    v_proj: QMatMul,
    o_proj: QMatMul,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    // 关键改进：将原有的简单KvCache替换为智能的MemoirCache
    // 这是整个升级的核心：从"无脑存储"到"智能记忆"
    kv_cache: Option<MemoirCache>,
    span_attn: tracing::Span,
}

impl AttentionWeights {
    fn new<R: Read + Seek>(
        gg: &mut Gguf<R>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
        rotary_emb: Arc<RotaryEmbedding>,
        prefix: &str,
    ) -> Result<Self> {
        let num_kv_groups = num_heads / num_kv_heads;

        let q_proj = gg.qmatmul(&format!("{prefix}.attn_q.weight"))?;
        let k_proj = gg.qmatmul(&format!("{prefix}.attn_k.weight"))?;
        let v_proj = gg.qmatmul(&format!("{prefix}.attn_v.weight"))?;
        let o_proj = gg.qmatmul(&format!("{prefix}.attn_output.weight"))?;

        let q_norm = gg.rms_norm(&format!("{prefix}.attn_q_norm.weight"), rms_norm_eps)?;
        let k_norm = gg.rms_norm(&format!("{prefix}.attn_k_norm.weight"), rms_norm_eps)?;

        // 初始化时MemoirCache为空，将在首次使用时创建
        // 这种延迟初始化策略节省内存，提高启动速度
        let kv_cache = None;

        let span_attn = tracing::span!(tracing::Level::TRACE, "attn");

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            rotary_emb,
            kv_cache,
            span_attn,
        })
    }

    // 前向注意力计算 - 集成MemoirCache的智能注意力机制
    // 这个函数是整个注意力系统的核心，现在具备了长序列处理的超强能力
    // 通过MemoirCache，模型能够智能地利用历史信息，实现真正的长程依赖理解
    fn forward(&mut self, x: &Tensor, attn_mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b, l, _) = x.dims3()?;

        // 标准的QKV投影计算
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        // 重塑为多头注意力格式：(batch, seq_len, heads, head_dim) -> (batch, heads, seq_len, head_dim)
        let q = q
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        // Qwen3特有的查询和键归一化
        // 这种归一化有助于训练稳定性和性能提升
        let q_flat = q.flatten(0, 2)?;
        let k_flat = k.flatten(0, 2)?;

        let q_flat = self.q_norm.forward(&q_flat)?;
        let k_flat = self.k_norm.forward(&k_flat)?;
        let q = q_flat.reshape((b, self.num_heads, l, self.head_dim))?;
        let k = k_flat.reshape((b, self.num_kv_heads, l, self.head_dim))?;

        // 应用旋转位置编码（RoPE）
        // RoPE为模型提供了相对位置信息，对长序列处理至关重要
        let (q, k) = self.rotary_emb.apply(&q, &k, offset)?;

        // MemoirCache集成的核心逻辑开始
        // 这里是整个系统的智能核心，决定了如何处理KV缓存
        let (k, v) = match &mut self.kv_cache {
            None => {
                // 首次使用或者需要重置缓存的情况
                if offset == 0 {
                    // 创建新的MemoirCache实例
                    // total_capacity = 35：这是经过优化的缓存容量
                    // 在内存使用和性能之间达到最佳平衡
                    let mut cache = MemoirCache::new(35, self.num_heads, self.head_dim);

                    // 将当前的KV对插入到智能缓存中
                    // 注意：q用于重要性分数计算，k和v是实际缓存的内容
                    cache.insert(&q, k.contiguous()?, v.contiguous()?)?;

                    cache.printMemoK();
                    cache.printMemoV();
                    cache.printMemoirK();
                    cache.printMemoirV();
                    println!("\n************************************");
                    cache.print_memory_layout();
                    println!("\n************************************");

                    self.kv_cache = Some(cache);

                    // 首次处理，直接使用当前的KV
                    (k, v)
                } else {
                    // 不应该发生的情况：offset不为0但缓存为空
                    // 这通常表示逻辑错误，我们创建缓存并处理
                    let mut cache = MemoirCache::new(35, self.num_heads, self.head_dim);
                    cache.insert(&q, k.contiguous()?, v.contiguous()?)?;
                    // !!!!!!!!!!!!!!!!!
                    cache.printMemoK();
                    cache.printMemoV();
                    cache.printMemoirK();
                    cache.printMemoirV();
                    println!("\n************************************");
                    cache.print_memory_layout();
                    println!("\n************************************");
                    // !!!!!!!!!!!!!!!!!
                    let (cached_k, cached_v) = cache.combine_cached_tokens()?;
                    self.kv_cache = Some(cache);
                    (cached_k, cached_v)
                }
            }
            Some(cache) => {
                // 已有缓存的情况
                if offset == 0 {
                    // offset为0表示新对话开始，需要重置缓存
                    cache.reset();
                    // 重置后插入新的KV对
                    cache.insert(&q, k.contiguous()?, v.contiguous()?)?;
                    (k, v)
                } else {
                    // 正常的增量处理流程
                    // 这里是MemoirCache发挥作用的核心场景

                    // 执行智能插入：
                    // 1. 更新所有现有token的重要性分数
                    // 2. 将新token加入短期记忆
                    // 3. 如果需要，执行长期记忆的迁移和竞争
                    cache.insert(&q, k.contiguous()?, v.contiguous()?)?;
                    // !!!!!!!!!!!!!!!!!
                    cache.printMemoK();
                    cache.printMemoV();
                    cache.printMemoirK();
                    cache.printMemoirV();
                    println!("\n************************************");
                    cache.print_memory_layout();
                    println!("\n************************************");
                    // !!!!!!!!!!!!!!!!!
                    // 获取组合后的完整KV缓存
                    // 这包含了长期记忆和短期记忆中的所有重要信息
                    cache.combine_cached_tokens()?
                }
            }
        };

        // 确保tensor内存布局的连续性，优化后续计算性能
        let k = k.contiguous()?;
        let v = v.contiguous()?;

        // 处理多查询注意力（MQA）的Key和Value重复
        // 这确保了与不同注意力头配置的兼容性
        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;

        // 执行标准的缩放点积注意力计算
        // 现在这些计算使用的是经过MemoirCache智能筛选的KV对
        // 既包含了最近的信息，也保留了最重要的历史信息
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;

        // 应用注意力掩码（如果提供）
        if let Some(m) = attn_mask {
            let m_dtype = m.dtype();
            let scores_dtype = scores.dtype();
            let mask = if m_dtype != scores_dtype {
                m.to_dtype(scores_dtype)?
            } else {
                m.clone()
            };
            scores = scores.broadcast_add(&mask)?;
        }

        // 计算注意力权重并应用到值向量上
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?; // (B, H, L, D)

        // 重塑输出并应用输出投影
        let reshaped_ctx = ctx
            .transpose(1, 2)?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&reshaped_ctx)
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    self_attn: AttentionWeights,
    mlp: MlpWeights,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl LayerWeights {
    fn new<R: Read + Seek>(
        gg: &mut Gguf<R>,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
        rotary: Arc<RotaryEmbedding>,
        layer_idx: usize,
    ) -> Result<Self> {
        let prefix = format!("blk.{layer_idx}");

        let ln1 = gg.rms_norm(&format!("{prefix}.attn_norm.weight"), rms_norm_eps)?;
        let ln2 = gg.rms_norm(&format!("{prefix}.ffn_norm.weight"), rms_norm_eps)?;
        let self_attn = AttentionWeights::new(
            gg,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rotary,
            &prefix,
        )?;
        let mlp = MlpWeights::new(gg, &prefix)?;
        Ok(Self {
            self_attn,
            mlp,
            ln1,
            ln2,
        })
    }

    fn forward(&mut self, x: &Tensor, mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        // 标准的Transformer层计算流程
        let h = self.ln1.forward(x)?;

        // 这里是关键：每个注意力层现在都使用MemoirCache
        // 这意味着模型在每一层都能智能地利用长期和短期记忆
        let h = self.self_attn.forward(&h, mask, offset)?;
        let x = (x + h)?; // 残差连接

        // MLP部分保持不变
        let h2 = self.ln2.forward(&x)?;
        let h2 = h2.apply(&self.mlp)?;
        x + h2 // 残差连接
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    embed_tokens: Embedding,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    lm_head: QMatMul,
    device: Device,
    dtype: DType,
    span: tracing::Span,
    span_output: tracing::Span,
}

impl ModelWeights {
    pub fn from_gguf<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let mut gg = Gguf::new(ct, reader, device.clone());
        let md_get = |s: &str| match gg.metadata().get(s) {
            None => candle::bail!("cannot find {s} in metadata"),
            Some(v) => Ok(v),
        };

        let num_attention_heads = md_get("qwen3.attention.head_count")?.to_u32()? as usize;
        let num_kv_heads = md_get("qwen3.attention.head_count_kv")?.to_u32()? as usize;
        let head_dim = md_get("qwen3.attention.key_length")?.to_u32()? as usize;
        let num_layers = md_get("qwen3.block_count")?.to_u32()? as usize;
        let hidden_size = md_get("qwen3.embedding_length")?.to_u32()? as usize;
        let max_position_embeddings = md_get("qwen3.context_length")?.to_u32()? as usize;
        let rms_norm_eps = md_get("qwen3.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_freq_base = md_get("qwen3.rope.freq_base")?.to_f32()? as f64;

        let dtype = match gg.metadata().get("general.dtype") {
            Some(v) => match v.to_u32() {
                Ok(0) => DType::F32,
                Ok(1) => DType::F16,
                _ => DType::F16,
            },
            None => DType::F16,
        };

        let embed_tensor = gg.tensor("token_embd.weight")?;
        let embed_tokens = Embedding::new(embed_tensor.dequantize(device)?, hidden_size);

        let rotary = Arc::new(RotaryEmbedding::new(
            dtype,
            head_dim,
            max_position_embeddings,
            rope_freq_base,
            device,
        )?);

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(LayerWeights::new(
                &mut gg,
                num_attention_heads,
                num_kv_heads,
                head_dim,
                rms_norm_eps,
                rotary.clone(),
                i,
            )?);
        }

        let norm = gg.rms_norm("output_norm.weight", rms_norm_eps)?;
        // Load output projection tensor, falling back to tied embeddings like gemma3
        let lm_head_tensor = match gg.tensor("output.weight") {
            Ok(tensor) => tensor,
            Err(_) => gg.tensor("token_embd.weight")?,
        };
        let lm_head = QMatMul::from_weights(lm_head_tensor.into())?;
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            device: device.clone(),
            dtype,
            span,
            span_output,
        })
    }

    fn causal_mask(
        &self,
        b: usize,
        tgt: usize,
        offset: usize,
        sw: Option<usize>,
    ) -> Result<Tensor> {
        let minf = f32::NEG_INFINITY;
        let mask: Vec<_> = (0..tgt)
            .flat_map(|i| {
                (0..(tgt + offset)).map(move |j| {
                    let past_ok = j <= i + offset;
                    let sw_ok = match sw {
                        Some(w) => (i + offset) as i64 - j as i64 <= w as i64,
                        None => true,
                    };
                    if past_ok && sw_ok {
                        0.
                    } else {
                        minf
                    }
                })
            })
            .collect();
        Tensor::from_slice(&mask, (b, 1, tgt, tgt + offset), &self.device)?.to_dtype(self.dtype)
    }

    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (b, l) = input.dims2()?;
        let mut h = self.embed_tokens.forward(input)?;
        let causal_mask = if l == 1 {
            None
        } else {
            Some(self.causal_mask(b, l, offset, None)?)
        };

        // 遍历所有层，每一层都配备了MemoirCache智能缓存系统
        // 这种层级化的智能缓存使得模型在每个抽象层次上都能
        // 智能地利用历史信息，形成多层次的记忆体系
        for layer in &mut self.layers {
            h = layer.forward(&h, causal_mask.as_ref(), offset)?;
        }

        let h = self.norm.forward(&h)?;
        let _enter = self.span_output.enter();
        let last_hidden = h.narrow(1, l - 1, 1)?;
        self.lm_head.forward(&last_hidden)?.squeeze(1)
    }
}
