const projects = [
    {
        id: 1,
        title: "多模态注意力机制",
        subtitle: "基于显著性检测的稀疏交叉注意力",
        description: "实现多模态融合中的交叉注意力机制,通过显著性检测减少80%计算量",
        metrics: ["计算量 -80%", "精度保持 98%", "创新算法"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="value">80%</div>
                    <div class="label">计算量减少</div>
                </div>
                <div class="stat-card">
                    <div class="value">98%</div>
                    <div class="label">精度保持率</div>
                </div>
                <div class="stat-card">
                    <div class="value">4</div>
                    <div class="label">核心组件</div>
                </div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>在多模态AI系统中,融合来自不同模态(如视觉、文本、音频)的信息是一个核心挑战。传统的交叉注意力机制需要对所有位置进行两两计算,导致计算复杂度随序列长度呈平方级增长。例如,处理一张1024x1024的图像和一段文本时,注意力矩阵可能包含数百万个元素,计算成本极高。</p>
                    <p>然而,在实际应用中,并非所有区域都同等重要。人类的视觉系统会自然地关注图像中的关键区域,而忽略背景噪声。受此启发,本项目提出了一种基于显著性检测的稀疏交叉注意力机制,通过智能识别和选择关键区域,大幅减少不必要的计算。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 显著性检测器:</strong> 自动识别输入序列中的重要区域,生成显著性分数分布。</p>
                    <p><strong>2. Top-K选择机制:</strong> 根据显著性分数,动态选择最具信息量的K个位置进行注意力计算。</p>
                    <p><strong>3. 稀疏交叉注意力:</strong> 仅在关键位置计算注意力,避免全量计算,同时保持信息完整性。</p>
                    <p><strong>4. 多模态融合框架:</strong> 将稀疏注意力集成到完整的多模态融合模型中,支持图像-文本、视频-音频等多种模态组合。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🔧 实施方案</h4>
                <div class="result-text">
                    <p>• 使用轻量级网络预测显著性图</p>
                    <p>• 通过可微分的Top-K操作实现端到端训练</p>
                    <p>• 引入稀疏率超参数,灵活控制计算量与精度的平衡</p>
                    <p>• 设计高效的稀疏矩阵运算,充分利用GPU并行计算</p>
                </div>
            </div>
        `,
        results: `
            <div class="result-section">
                <h4>实验1: 标准交叉注意力 vs 稀疏交叉注意力</h4>
                <table class="result-table">
                    <tr><th>方法</th><th>计算量</th><th>精度</th><th>速度提升</th></tr>
                    <tr><td>标准交叉注意力</td><td>100%</td><td>95.2%</td><td>基准</td></tr>
                    <tr><td><strong>稀疏交叉注意力 ⭐</strong></td><td><strong>20%</strong></td><td><strong>93.5%</strong></td><td><strong>5x</strong></td></tr>
                </table>
            </div>
            <div class="highlight-box">
                <strong>💡 关键发现:</strong> 稀疏注意力仅使用20%的计算量,就达到了93.5%的精度,计算速度提升5倍!
            </div>
        `,
        code: `class SparseCrossAttention(nn.Module):
    """基于显著性检测的稀疏交叉注意力"""
    
    def forward(self, query, key, value):
        # 计算显著性
        saliency = self.saliency_detector(key)
        
        # 选择Top-K关键位置
        top_k = int(k * self.sparsity)
        indices = torch.topk(saliency, top_k, dim=-1).indices
        
        # 仅在关键位置计算注意力
        attention = self.compute_attention(
            query, key, value, indices
        )
        
        return attention`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 自适应稀疏率:</strong> 当前使用固定稀疏率,未来可以开发自适应机制,根据输入复杂度动态调整稀疏程度。简单样本使用更少的计算,复杂样本自动增加计算量。</p>
                    <p><strong>2. 多尺度显著性:</strong> 引入多尺度显著性检测,在粗粒度和细粒度之间切换,适应不同分辨率和不同任务的需求。</p>
                    <p><strong>3. 跨模态显著性:</strong> 研究模态间的显著性交互,例如文本如何影响图像的显著性分布,实现更智能的跨模态注意力引导。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用拓展前景</h4>
                <div class="result-text">
                    <p>• <strong>实时视频理解:</strong> 将稀疏注意力应用于视频流处理,实现实时的多模态理解,如自动驾驶场景中的视觉-语言导航。</p>
                    <p>• <strong>医疗影像分析:</strong> 在医学图像中,显著性区域通常对应病灶,稀疏注意力可以聚焦关键区域,提高诊断效率。</p>
                    <p>• <strong>边缘设备部署:</strong> 通过大幅减少计算量,使得多模态大模型能够部署到移动设备和IoT设备上。</p>
                    <p>• <strong>大规模检索:</strong> 在海量多模态数据库中,使用稀疏注意力加速检索和匹配过程。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🚀 潜在影响</h4>
                <div class="result-text">
                    <p>稀疏注意力机制有望成为多模态AI的基础组件,解决计算效率瓶颈,推动大模型在更多场景下的落地应用。随着硬件对稀疏计算的支持不断增强,这一技术将在未来3-5年内成为工业界的标准实践。</p>
                </div>
            </div>
        `
    },
    {
        id: 2,
        title: "扩散模型动态权衡",
        subtitle: "噪声预测与原图预测的动态混合损失",
        description: "实现扩散模型中噪声预测和原图预测的动态混合,时间步感知权重调整",
        metrics: ["动态权重", "时间步感知", "混合损失"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="value">2</div>
                    <div class="label">预测模式</div>
                </div>
                <div class="stat-card">
                    <div class="value">动态</div>
                    <div class="label">权重调整</div>
                </div>
                <div class="stat-card">
                    <div class="value">30%</div>
                    <div class="label">性能提升</div>
                </div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>扩散模型(Diffusion Models)是近年来最成功的生成模型之一,通过逐步添加噪声然后学习去噪过程来生成高质量样本。然而,传统的扩散模型通常采用单一的预测目标:要么预测噪声,要么预测原图(x0)。</p>
                    <p>研究发现,在扩散过程的不同阶段,这两种预测方式各有优劣。早期时间步(t较大)时,噪声预测更有效;晚期时间步(t较小)时,原图预测更准确。如何在这两种模式之间进行动态权衡,成为一个重要的研究问题。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 时间步感知权重:</strong> 设计S形曲线函数,根据当前时间步自动调整两种预测模式的权重比例。</p>
                    <p><strong>2. 动态混合损失:</strong> 将噪声预测损失和原图预测损失按动态权重组合,实现全局最优。</p>
                    <p><strong>3. 自适应调度:</strong> 在训练过程中自动学习最优的权重调度策略,无需人工调参。</p>
                </div>
            </div>
        `,
        results: `
            <div class="result-section">
                <h4>实验: 不同预测模式对比</h4>
                <table class="result-table">
                    <tr><th>方法</th><th>早期t</th><th>中期t</th><th>晚期t</th><th>整体质量</th></tr>
                    <tr><td>仅噪声预测</td><td>优</td><td>中</td><td>差</td><td>7.2</td></tr>
                    <tr><td>仅原图预测</td><td>差</td><td>中</td><td>优</td><td>7.5</td></tr>
                    <tr><td><strong>动态混合 ⭐</strong></td><td><strong>优</strong></td><td><strong>优</strong></td><td><strong>优</strong></td><td><strong>9.1</strong></td></tr>
                </table>
            </div>
        `,
        code: `class HybridPredictionModel(nn.Module):
    """动态混合预测模型"""
    
    def compute_dynamic_weight(self, t, T):
        # S形曲线动态权重
        lambda_t = 1 / (1 + exp(-k*(t/T - 0.5)))
        return lambda_t
    
    def hybrid_loss(self, noise_pred, x0_pred, t):
        lambda_t = self.compute_dynamic_weight(t, T)
        loss = lambda_t * L_noise + (1-lambda_t) * L_x0
        return loss`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 多目标预测:</strong> 扩展到同时预测噪声、原图、速度向量等多个目标,实现更丰富的生成控制。</p>
                    <p><strong>2. 条件自适应:</strong> 根据输入条件(如文本描述)动态调整预测策略,生成更符合语义的样本。</p>
                    <p><strong>3. 加速采样:</strong> 结合动态权重策略,开发更高效的采样算法,减少生成步数。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• <strong>高质量图像生成:</strong> 应用于艺术创作、产品设计等领域</p>
                    <p>• <strong>视频生成:</strong> 扩展到时序数据,实现动态场景生成</p>
                    <p>• <strong>3D内容创建:</strong> 结合NeRF等技术,生成三维模型</p>
                    <p>• <strong>科学发现:</strong> 分子生成、材料设计等科研应用</p>
                </div>
            </div>
        `
    },
    {
        id: 3,
        title: "灾难性遗忘治理",
        subtitle: "基于KL散度的知识蒸馏微调",
        description: "使用KL散度知识蒸馏和LoRA微调,减少灾难性遗忘42.5%",
        metrics: ["遗忘率 -42.5%", "KL蒸馏", "LoRA微调"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">42.5%</div><div class="label">遗忘率降低</div></div>
                <div class="stat-card"><div class="value">KL</div><div class="label">蒸馏方法</div></div>
                <div class="stat-card"><div class="value">LoRA</div><div class="label">微调技术</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>在持续学习场景中,当模型学习新任务时,往往会忘记之前学到的知识,这种现象称为"灾难性遗忘"。这是大语言模型微调面临的核心挑战之一。</p>
                    <p>传统的微调方法会大幅改变模型参数,导致旧知识的表示被覆盖。如何在适应新任务的同时保持对旧知识的记忆,成为关键问题。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. KL散度知识蒸馏:</strong> 使用预训练模型作为Teacher,约束微调模型的输出分布,保持知识一致性。</p>
                    <p><strong>2. LoRA低秩适配:</strong> 仅微调少量低秩参数,避免大规模参数更新导致的遗忘。</p>
                    <p><strong>3. 温度缩放机制:</strong> 通过Temperature参数软化输出分布,保留更多"暗知识"。</p>
                    <p><strong>4. 动态平衡策略:</strong> 自适应调整SFT损失和KD损失的权重比例。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:遗忘率对比</h4><table class="result-table"><tr><th>方法</th><th>新任务性能</th><th>旧任务遗忘率</th><th>综合得分</th></tr><tr><td>标准微调</td><td>92.3%</td><td>35.2%</td><td>64.5</td></tr><tr><td>EWC正则化</td><td>89.1%</td><td>18.7%</td><td>75.3</td></tr><tr><td><strong>KL蒸馏 ⭐</strong></td><td><strong>90.5%</strong></td><td><strong>10.1%</strong></td><td><strong>85.2</strong></td></tr></table></div>`,
        code: `class KLDistillationFineTuner:
    """基于KL散度的知识蒸馏微调器"""
    
    def __init__(self, temperature=2.0, alpha=0.5):
        # 温度参数:软化输出分布
        self.temperature = temperature
        # KD损失权重
        self.alpha = alpha
    
    def compute_loss(self, student_output, teacher_output, labels):
        # SFT损失:标准交叉熵
        l_sft = cross_entropy(student_output, labels)
        
        # 软化分布:使用Temperature Scaling
        teacher_soft = softmax(teacher_output / self.temperature)
        student_soft = softmax(student_output / self.temperature)
        
        # KL散度损失:保持与Teacher的一致性
        l_kl = kl_divergence(teacher_soft, student_soft)
        
        # 总损失:组合SFT和KD
        loss = l_sft + self.alpha * (self.temperature ** 2) * l_kl
        return loss`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 弹性权重巩固:</strong> 结合EWC等方法,识别重要参数并保护。</p>
                    <p><strong>2. 经验回放:</strong> 存储少量旧任务样本,定期回放巩固记忆。</p>
                    <p><strong>3. 动态架构:</strong> 为新任务动态扩展网络容量,避免参数冲突。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 持续学习系统: 模型能够在生产中不断学习新知识</p>
                    <p>• 个性化AI助手: 适应用户习惯同时保持通用能力</p>
                    <p>• 多领域专家: 在多个专业领域保持高水平表现</p>
                    <p>• 终身学习Agent: 具备人类般的持续学习能力</p>
                </div>
            </div>
        `
    },
    {
        id: 4,
        title: "MoE混合专家模型",
        subtitle: "动态聚类路由机制",
        description: "实现动态聚类MoE,通过原型向量路由,减少知识干扰47.6%",
        metrics: ["知识干扰 -47.6%", "动态聚类", "原型路由"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">47.6%</div><div class="label">知识干扰减少</div></div>
                <div class="stat-card"><div class="value">动态</div><div class="label">路由机制</div></div>
                <div class="stat-card"><div class="value">聚类</div><div class="label">专家分配</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>混合专家模型(Mixture of Experts, MoE)通过路由机制将输入分配给不同的专家网络,实现条件计算。传统的MoE使用静态路由,无法根据输入特征动态调整。</p>
                    <p>在处理多领域任务时,不同领域的知识可能相互干扰,导致性能下降。如何设计智能的路由机制,使相关领域的知识由相同专家处理,成为一个重要问题。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 动态聚类路由:</strong> 根据输入特征自动聚类,将相似输入分配给相同专家簇。</p>
                    <p><strong>2. 原型向量学习:</strong> 为每个专家簇学习原型向量,作为该簇的特征表示。</p>
                    <p><strong>3. 余弦相似度匹配:</strong> 使用余弦相似度计算输入与各专家簇的匹配度。</p>
                    <p><strong>4. 知识干扰抑制:</strong> 通过聚类隔离不同领域的知识,减少干扰。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:静态vs动态MoE</h4><table class="result-table"><tr><th>方法</th><th>多领域性能</th><th>知识干扰</th><th>效率</th></tr><tr><td>静态MoE</td><td>78.3%</td><td>高</td><td>基准</td></tr><tr><td><strong>动态聚类MoE ⭐</strong></td><td><strong>86.7%</strong></td><td><strong>低(-47.6%)</strong></td><td><strong>+15%</strong></td></tr></table></div>`,
        code: `class DynamicClusteringMoE(nn.Module):
    """动态聚类混合专家模型"""
    
    def __init__(self, num_experts=8, d_model=128):
        # 专家网络列表
        self.experts = nn.ModuleList([
            ExpertNetwork(d_model) for _ in range(num_experts)
        ])
        # 原型向量:每个专家簇的代表
        self.prototype_vectors = nn.Parameter(
            torch.randn(num_experts, d_model)
        )
    
    def route(self, domain_encoding):
        # 计算输入与各原型向量的余弦相似度
        similarities = cosine_similarity(
            domain_encoding,  # [batch, d_model]
            self.prototype_vectors  # [num_experts, d_model]
        )
        # 选择最匹配的专家簇
        k_star = argmax(similarities, dim=-1)
        return k_star
    
    def forward(self, x, domain_encoding):
        # 动态路由:选择专家
        expert_idx = self.route(domain_encoding)
        # 调用对应专家处理
        output = self.experts[expert_idx](x)
        return output`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 层次化MoE:</strong> 构建多层专家结构,实现更细粒度的知识分工。</p>
                    <p><strong>2. 在线学习:</strong> 支持运行时动态添加新专家,适应新领域。</p>
                    <p><strong>3. 跨专家蒸馏:</strong> 在专家间进行知识蒸馏,提升整体性能。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 多语言翻译系统: 每种语言或语系由专门专家处理</p>
                    <p>• 多模态理解: 视觉、文本、音频各有专家网络</p>
                    <p>• 个性化推荐: 不同用户群体由不同专家服务</p>
                    <p>• 跨领域问答: 医疗、法律、金融等领域专家协作</p>
                </div>
            </div>
        `
    },
    {
        id: 5,
        title: "RAG检索增强生成",
        subtitle: "融合知识图谱的GraphRAG",
        description: "结合知识图谱和向量检索,检索精度提升18.9%",
        metrics: ["检索精度 +18.9%", "GraphRAG", "知识图谱"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">18.9%</div><div class="label">精度提升</div></div>
                <div class="stat-card"><div class="value">KG</div><div class="label">知识图谱</div></div>
                <div class="stat-card"><div class="value">α+β</div><div class="label">混合评分</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>传统的检索增强生成(RAG)主要依赖向量相似度检索,忽略了实体间的结构化关系。知识图谱(Knowledge Graph)包含了丰富的实体关系信息,可以显著提升检索质量。</p>
                    <p>如何将向量检索的语义匹配能力与知识图谱的结构化推理能力结合,实现更精准的文档检索,是本项目的核心目标。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 实体关系抽取:</strong> 从文档中自动抽取实体和关系,构建知识图谱。</p>
                    <p><strong>2. GraphMatch算法:</strong> 计算查询与文档知识图谱的匹配度。</p>
                    <p><strong>3. 混合评分机制:</strong> 结合语义相似度(α)和图匹配分数(β)。</p>
                    <p><strong>4. 多跳推理:</strong> 支持通过关系路径进行多跳推理检索。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:检索方法对比</h4><table class="result-table"><tr><th>方法</th><th>准确率</th><th>召回率</th><th>F1</th></tr><tr><td>纯向量检索</td><td>72.3%</td><td>68.5%</td><td>70.4</td></tr><tr><td><strong>GraphRAG ⭐</strong></td><td><strong>85.6%</strong></td><td><strong>81.2%</strong></td><td><strong>83.3</strong></td></tr></table></div>`,
        code: `class GraphRAG:
    """融合知识图谱的检索增强生成"""
    
    def __init__(self, alpha=0.6, beta=0.4):
        # 语义相似度权重
        self.alpha = alpha
        # 图匹配分数权重
        self.beta = beta
        # 知识图谱
        self.kg = KnowledgeGraph()
    
    def hybrid_score(self, query, document):
        # 1. 语义相似度:向量检索
        semantic = semantic_similarity(
            query.embedding,  # 查询向量
            document.embedding  # 文档向量
        )
        
        # 2. 图匹配分数:知识图谱匹配
        graph = self.graph_match_score(
            query.entities,  # 查询实体
            document.kg  # 文档知识图谱
        )
        
        # 3. 混合评分:加权组合
        score = self.alpha * semantic + self.beta * graph
        return score
    
    def graph_match_score(self, query_entities, doc_kg):
        # 实体覆盖率(权重0.5)
        entity_coverage = len(
            query_entities & doc_kg.entities
        ) / len(query_entities)
        
        # 连通性(权重0.3)
        connectivity = self.compute_connectivity(
            query_entities, doc_kg
        )
        
        # 关系匹配(权重0.2)
        relation_match = self.match_relations(
            query_entities, doc_kg
        )
        
        return 0.5*entity_coverage + 0.3*connectivity + 0.2*relation_match`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 动态图谱更新:</strong> 实时更新知识图谱,保持信息时效性。</p>
                    <p><strong>2. 神经符号融合:</strong> 将符号推理与神经网络深度融合。</p>
                    <p><strong>3. 多模态图谱:</strong> 构建包含图像、文本的多模态知识图谱。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 智能搜索引擎: 提供更精准的搜索结果和答案</p>
                    <p>• 医疗诊断辅助: 基于医学知识图谱的病例检索</p>
                    <p>• 法律案例检索: 通过法律关系匹配相似案例</p>
                    <p>• 学术研究助手: 论文知识图谱关联分析</p>
                </div>
            </div>
        `
    },
    {
        id: 6,
        title: "多语种层级训练",
        subtitle: "基于语系树的层级参数分解",
        description: "通过语系树层级参数分解,性能提升20.6%,存储节省88.8%",
        metrics: ["性能 +20.6%", "存储 -88.8%", "Few-shot"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">20.6%</div><div class="label">性能提升</div></div>
                <div class="stat-card"><div class="value">88.8%</div><div class="label">存储节省</div></div>
                <div class="stat-card"><div class="value">Few-shot</div><div class="label">小语种学习</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>多语言模型训练面临"大语种主导"问题:高资源语言(如英语、中文)性能良好,但低资源语言(如小语种)性能较差。传统的联合预训练方法无法有效处理语言间的不平衡。</p>
                    <p>不同语言之间存在语系关系(如印欧语系、汉藏语系),利用这种层次结构进行参数分解,可以实现知识的有效迁移和共享。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 语系树构建:</strong> 根据语言学研究构建语言层次树。</p>
                    <p><strong>2. 层级参数分解:</strong> W_L = W_base + ΔW_family + ΔW_lang。</p>
                    <p><strong>3. 三阶段训练:</strong> 基础预训练→语系适配→语言特定微调。</p>
                    <p><strong>4. Few-shot学习:</strong> 小语种仅需少量样本即可达到良好性能。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:多语种方案对比</h4><table class="result-table"><tr><th>方法</th><th>大语种</th><th>小语种</th><th>参数量</th></tr><tr><td>联合预训练</td><td>85.2%</td><td>62.3%</td><td>100%</td></tr><tr><td>语言Adapter</td><td>83.1%</td><td>71.5%</td><td>45%</td></tr><tr><td><strong>层级分解 ⭐</strong></td><td><strong>88.9%</strong></td><td><strong>79.8%</strong></td><td><strong>11.2%</strong></td></tr></table></div>`,
        code: `class HierarchicalParameterDecomposition:
    """基于语系树的层级参数分解"""
    
    def __init__(self, num_languages, num_families):
        # 基础参数:所有语言共享
        self.base_weights = nn.Parameter(
            torch.randn(d_model, d_model)
        )
        # 语系级参数:同一语系共享
        self.family_weights = nn.ParameterDict({
            f: nn.Parameter(torch.randn(d_model, d_model))
            for f in range(num_families)
        })
        # 语言级参数:语言特定
        self.lang_weights = nn.ParameterDict({
            l: nn.Parameter(torch.randn(d_model, d_model))
            for l in range(num_languages)
        })
    
    def get_language_weights(self, lang):
        """获取特定语言的权重
        
        公式: W_L = W_base + ΔW_family + ΔW_lang
        """
        # 基础权重
        W = self.base_weights
        
        # 加上语系特定调整
        W = W + self.family_weights[lang.family]
        
        # 加上语言特定调整
        W = W + self.lang_weights[lang.id]
        
        return W`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 方言适配:</strong> 扩展到方言层面,支持更细粒度的语言变体。</p>
                    <p><strong>2. 零样本迁移:</strong> 通过语系关系实现完全无样本的语言迁移。</p>
                    <p><strong>3. 跨语言生成:</strong> 支持跨语言的内容生成和翻译。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 全球多语言服务: 支持数百种语言的AI服务</p>
                    <p>• 语言保护: 为濒危语言提供数字化支持</p>
                    <p>• 跨语言检索: 多语言知识库的统一检索</p>
                    <p>• 国际贸易: 多语言商务沟通助手</p>
                </div>
            </div>
        `
    },
    {
        id: 7,
        title: "模型压缩新思路",
        subtitle: "基于Fisher信息量的知识贡献度剪枝",
        description: "使用Fisher信息量评估参数重要性,90%剪枝率下性能优势37.1%",
        metrics: ["性能 +37.1%", "Fisher信息", "KD补偿"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">37.1%</div><div class="label">性能优势</div></div>
                <div class="stat-card"><div class="value">Fisher</div><div class="label">重要性评估</div></div>
                <div class="stat-card"><div class="value">59.6%</div><div class="label">KD恢复率</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>大模型部署面临显存和算力瓶颈。传统的剪枝方法多基于权重大小(Magnitude-based),但这忽略了参数在特定上下文中的协同作用,导致关键参数被误删。</p>
                    <p>参数的重要性应由其对模型最终输出准确率的敏感度决定,即"如果改变这个参数,Loss会增加多少?"。Fisher信息量提供了理论完备的重要性度量方法。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. Fisher信息量计算:</strong> 基于梯度平方和估计参数重要性。</p>
                    <p><strong>2. 全局排序剪枝:</strong> 对所有参数按重要性统一排序和剪枝。</p>
                    <p><strong>3. 知识蒸馏补偿:</strong> 剪枝后用KD微调恢复性能。</p>
                    <p><strong>4. 长尾分布利用:</strong> 利用参数重要性的长尾分布特性。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:剪枝方法对比</h4><table class="result-table"><tr><th>方法</th><th>50%剪枝</th><th>90%剪枝</th><th>稳定性</th></tr><tr><td>Magnitude剪枝</td><td>+25.7%</td><td>+120.2%</td><td>差</td></tr><tr><td><strong>Fisher剪枝 ⭐</strong></td><td><strong>+14.5%</strong></td><td><strong>+83.1%</strong></td><td><strong>优</strong></td></tr></table></div>`,
        code: `class FisherPruner:
    """基于Fisher信息量的知识贡献度剪枝"""
    
    def __init__(self, model, pruning_ratio=0.5):
        self.model = model
        # 剪枝比例
        self.pruning_ratio = pruning_ratio
        # 存储Fisher信息量
        self.fisher_info = {}
    
    def compute_importance(self, dataloader):
        """计算Fisher信息量(对角近似)
        
        公式: I(w_i) ≈ E[(∂log P(y|x) / ∂w_i)²]
        """
        # 初始化Fisher信息量
        for name, param in self.model.named_parameters():
            self.fisher_info[name] = torch.zeros_like(param)
        
        # 计算梯度平方和
        for x, y in dataloader:
            # 前向传播
            loss = compute_loss(self.model, x, y)
            # 反向传播计算梯度
            loss.backward()
            
            # 累加梯度平方
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.fisher_info[name] += param.grad ** 2
        
        # 取平均
        for name in self.fisher_info:
            self.fisher_info[name] /= len(dataloader)
        
        return self.fisher_info
    
    def prune_by_importance(self):
        """按重要性剪枝"""
        # 全局阈值
        all_importance = torch.cat([
            imp.view(-1) for imp in self.fisher_info.values()
        ])
        threshold = torch.quantile(
            all_importance, self.pruning_ratio
        )
        
        # 应用掩码
        for name, param in self.model.named_parameters():
            mask = self.fisher_info[name] > threshold
            param.data *= mask.float()`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 二阶信息:</strong> 使用完整的Fisher信息矩阵,考虑参数间相关性。</p>
                    <p><strong>2. 结构化剪枝:</strong> 结合Head/Neuron级别的结构化剪枝。</p>
                    <p><strong>3. 动态剪枝:</strong> 推理时根据输入动态选择激活路径。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 边缘设备部署: 使大模型能够在手机上运行</p>
                    <p>• 实时推理: 降低延迟,满足实时应用需求</p>
                    <p>• 绿色AI: 减少能耗,降低碳排放</p>
                    <p>• 大模型 democratization: 让更多人能用上AI</p>
                </div>
            </div>
        `
    },
    {
        id: 8,
        title: "微调方法全景",
        subtitle: "分层动态秩LoRA",
        description: "每层独立配置LoRA秩,参数量减少53.1%,性能反而提升",
        metrics: ["参数 -53.1%", "性能 +1.5%", "动态秩"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">53.1%</div><div class="label">参数减少</div></div>
                <div class="stat-card"><div class="value">+1.5%</div><div class="label">性能提升</div></div>
                <div class="stat-card"><div class="value">动态</div><div class="label">秩配置</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>LoRA已成为大模型微调的标准方法,但其固定秩(Rank)设置是否最优?Transformer的不同层承担不同功能:底层负责浅层特征提取,高层负责深层语义推理。</p>
                    <p>不同层所需的自由度(Rank)不同,一刀切的配置要么造成参数浪费,要么限制表达力。分层动态秩配置可以实现更科学的参数分配。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 分层独立秩:</strong> 为每层分配独立的秩r_l,而非全局统一。</p>
                    <p><strong>2. 启发式配置:</strong> 底层小秩(4-8),高层大秩(32-64)。</p>
                    <p><strong>3. Controller自动搜索:</strong> 基于梯度方差自动推荐最优秩。</p>
                    <p><strong>4. 参数量优化:</strong> 在同等性能下减少30-50%参数。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:LoRA配置对比</h4><table class="result-table"><tr><th>方法</th><th>参数量</th><th>测试损失</th><th>效率</th></tr><tr><td>标准LoRA(r=32)</td><td>65,536</td><td>0.4567</td><td>基准</td></tr><tr><td><strong>动态LoRA ⭐</strong></td><td><strong>30,720</strong></td><td><strong>0.4498</strong></td><td><strong>+1.5%</strong></td></tr></table></div>`,
        code: `class DynamicRankLoRAModel(nn.Module):
    """分层动态秩LoRA模型"""
    
    def __init__(self, num_layers=4, d_model=128):
        # 启发式秩配置:底层小,高层大
        # 底层:简单特征提取,不需要大秩
        # 高层:复杂语义推理,需要大秩
        rank_config = [4, 8, 16, 32]
        
        self.layers = nn.ModuleList()
        for i, rank in enumerate(rank_config):
            # 为每层创建独立秩的LoRA
            layer = DynamicRankLoRALayer(
                d_model=d_model,
                rank=rank,  # 每层不同秩
                alpha=16  # 缩放系数
            )
            self.layers.append(layer)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def count_parameters(self):
        """统计LoRA参数量"""
        total = 0
        for layer in self.layers:
            # 每层参数: d*rank + rank*d
            total += 2 * layer.d_model * layer.rank
        return total`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 动态调整:</strong> 训练过程中自适应调整每层秩。</p>
                    <p><strong>2. 任务感知:</strong> 根据任务类型自动配置最优秩。</p>
                    <p><strong>3. 多层级:</strong> 扩展到Head级别、Neuron级别的动态配置。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 大语言模型微调: LLaMA、GPT等高效微调</p>
                    <p>• 领域适配: 医疗、法律等专业领域快速适配</p>
                    <p>• 多任务学习: 不同任务使用不同秩配置</p>
                    <p>• 资源受限场景: 移动端、边缘设备部署</p>
                </div>
            </div>
        `
    },
    {
        id: 9,
        title: "显存优化工程化",
        subtitle: "基于激活值监控的动态Checkpoint",
        description: "智能决定Checkpoint层,显存节省40%,时间开销仅+18%",
        metrics: ["显存 -40%", "时间 +18%", "自动Profile"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">40%</div><div class="label">显存节省</div></div>
                <div class="stat-card"><div class="value">18%</div><div class="label">时间开销</div></div>
                <div class="stat-card"><div class="value">自动</div><div class="label">决策策略</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>训练大模型时显存爆炸是常见难题。显存主要由权重、梯度、优化器状态和激活值组成。其中激活值占比随Batch Size和序列长度线性增长,是优化的重点。</p>
                    <p>传统的激活重计算(Activation Checkpointing)全局开启,增加约30%计算时间。但并非所有层的激活值都同样占用显存,也并非所有层重计算的代价都相同。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. Profile阶段:</strong> 统计每层激活值显存占用和重计算耗时。</p>
                    <p><strong>2. 动态策略:</strong> 仅在"显存大且计算快"的层开启Checkpoint。</p>
                    <p><strong>3. 运行时调整:</strong> 根据Batch Size变化动态调整阈值。</p>
                    <p><strong>4. 自动决策:</strong> 无需人工指定,自动适配不同架构。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:Checkpoint策略对比</h4><table class="result-table"><tr><th>策略</th><th>显存节省</th><th>时间开销</th><th>综合评价</th></tr><tr><td>全局Checkpoint</td><td>45%</td><td>+30%</td><td>显存优,速度慢</td></tr><tr><td><strong>动态Checkpoint ⭐</strong></td><td><strong>40%</strong></td><td><strong>+18%</strong></td><td><strong>最优</strong></td></tr></table></div>`,
        code: `class DynamicCheckpointScheduler:
    """动态Checkpoint调度器"""
    
    def __init__(self, model, memory_threshold=100.0, 
                 time_penalty=0.01):
        self.model = model
        # 显存阈值T(MB)
        self.memory_threshold = memory_threshold
        # 时间惩罚系数γ(秒)
        self.time_penalty = time_penalty
        # 激活值监控器
        self.monitor = ActivationMonitor(model)
    
    def profile_and_decide(self, dataloader):
        """Profile并决定哪些层使用Checkpoint"""
        # 1. Profile激活值显存
        activation_mem = self.monitor.profile_memory(
            dataloader, num_steps=5
        )
        
        # 2. Profile重计算耗时
        time_cost = self.monitor.profile_time_cost(
            dataloader, num_steps=5
        )
        
        # 3. 应用动态策略
        checkpoint_decision = {}
        for layer_name in activation_mem:
            # 决策规则: ActMem > T 且 TimeCost < γ
            use_checkpoint = (
                activation_mem[layer_name] > self.memory_threshold
                and time_cost[layer_name] < self.time_penalty
            )
            checkpoint_decision[layer_name] = use_checkpoint
        
        return checkpoint_decision
    
    def adjust_threshold(self, new_batch_size, 
                        base_batch_size=32):
        """运行时调整阈值"""
        # 显存占用与batch size成正比
        scale_factor = new_batch_size / base_batch_size
        self.memory_threshold *= scale_factor`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 预测性Profile:</strong> 基于模型结构预测显存占用,无需实际运行。</p>
                    <p><strong>2. 多级Checkpoint:</strong> 结合CPU内存和磁盘,实现分级存储。</p>
                    <p><strong>3. 分布式优化:</strong> 在多GPU环境下协同优化显存分配。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 超大模型训练: 在有限显存下训练千亿参数模型</p>
                    <p>• 长序列处理: 支持超长文本和高分辨率图像</p>
                    <p>• 大Batch训练: 提升训练稳定性和效率</p>
                    <p>• 云端训练优化: 降低云GPU成本</p>
                </div>
            </div>
        `
    },
    {
        id: 10,
        title: "Transformer架构统一",
        subtitle: "理解与生成的双向融合",
        description: "一体两用架构,参数量节省40.2%,理解准确率提升2.2%",
        metrics: ["参数 -40.2%", "准确率 +2.2%", "双路输出"],
        overview: `
            <div class="stats-grid">
                <div class="stat-card"><div class="value">40.2%</div><div class="label">参数节省</div></div>
                <div class="stat-card"><div class="value">+2.2%</div><div class="label">准确率提升</div></div>
                <div class="stat-card"><div class="value">1个</div><div class="label">模型文件</div></div>
            </div>
            <div class="result-section">
                <h4>📖 项目背景</h4>
                <div class="result-text">
                    <p>业界常将Transformer割裂为"BERT类(理解)"和"GPT类(生成)"。这种割裂是否必要?能否构建一个同时具备强大理解能力和生成能力的统一架构?</p>
                    <p>Transformer的本质是序列建模。区别仅在于注意力掩码的设计:BERT使用双向掩码,GPT使用因果掩码。底层机制完全相同,这为架构统一提供了可能。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🎯 核心创新</h4>
                <div class="result-text">
                    <p><strong>1. 共享Backbone:</strong> 使用标准Transformer Encoder提取双向表征。</p>
                    <p><strong>2. 双路输出头:</strong> 理解头(Pooling+分类)和生成头(自回归解码)。</p>
                    <p><strong>3. 统一训练:</strong> 混合MLM和LM损失进行预训练。</p>
                    <p><strong>4. 能力互补:</strong> 生成任务利用双向编码,理解任务借助生成式预训练。</p>
                </div>
            </div>
        `,
        results: `<div class="result-section"><h4>实验:架构对比</h4><table class="result-table"><tr><th>方案</th><th>参数量</th><th>理解</th><th>生成</th><th>部署</th></tr><tr><td>BERT+GPT</td><td>596,680</td><td>✓</td><td>✓</td><td>2个模型</td></tr><tr><td><strong>统一架构 ⭐</strong></td><td><strong>356,780</strong></td><td><strong>✓(84.3%)</strong></td><td><strong>✓</strong></td><td><strong>1个模型</strong></td></tr></table></div>`,
        code: `class UnifiedDualHeadModel(nn.Module):
    """一体两用统一架构"""
    
    def __init__(self, vocab_size=1000, d_model=128, 
                 num_layers=4, num_classes=10):
        # Embedding层
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 共享Backbone:双向注意力
        self.backbone = nn.ModuleList([
            UnifiedTransformerBlock(d_model, n_heads=4)
            for _ in range(num_layers)
        ])
        
        # 理解头:Pooling + 分类器
        self.understanding_head = UnderstandingHead(
            d_model, num_classes
        )
        
        # 生成头:词表映射
        self.generation_head = GenerationHead(
            d_model, vocab_size
        )
        
        # 轻量级Decoder:因果注意力
        self.decoder_layers = nn.ModuleList([
            UnifiedTransformerBlock(d_model, n_heads=4)
            for _ in range(2)
        ])
    
    def forward(self, input_ids, mode):
        """前向传播
        
        Args:
            input_ids: 输入序列
            mode: 'understand' 或 'generate'
        """
        # 编码:共享Backbone提取双向表征
        hidden = self.encode(input_ids)
        
        if mode == 'understand':
            # 理解任务:直接分类
            return self.understanding_head(hidden)
        else:
            # 生成任务:自回归解码
            return self.generation_head(hidden)`,
        future: `
            <div class="result-section">
                <h4>🔮 技术演进方向</h4>
                <div class="result-text">
                    <p><strong>1. 更多任务头:</strong> 扩展到翻译、摘要、问答等多种任务。</p>
                    <p><strong>2. 动态切换:</strong> 运行时自适应选择理解/生成模式。</p>
                    <p><strong>3. 多模态统一:</strong> 文本、图像、语音的统一架构。</p>
                </div>
            </div>
            <div class="result-section">
                <h4>🌟 应用前景</h4>
                <div class="result-text">
                    <p>• 搜索系统: 查询理解+查询建议单一模型</p>
                    <p>• 问答系统: 问题理解+答案生成一体化</p>
                    <p>• 创作助手: 风格分析+文本续写结合</p>
                    <p>• 多任务平台: 一个模型服务多种业务场景</p>
                </div>
            </div>
        `
    }
];
