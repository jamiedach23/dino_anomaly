# 缺陷视觉残差与文本残差的表征相似性分析

基于 MVTec AD 的探索性实验。先在榛子的四类缺陷上比较 DINOv2 与 CLIP，再固定视觉特征，比较 CLIP Text、MPNet、RoBERTa 和 Meta-Llama-3-8B-Instruct。后续实验覆盖类别抽样、分半可靠性、逐标签相关和已知缺陷区域的检索。

**研究边界**　视觉特征提取使用真实缺陷掩码（GT）。检索使用带标签的异常参考或参考缺陷距离，所报告的 AP 衡量已知候选区域的排序。仅凭这些结果无法判断整图自动分割、纯正常样本训练或完全未见概念的定位能力。

## 结果速览

| 文本编码器 | 榛子四类双残差 ρ | 全部 48 类双残差 ρ | 留出标签检索平均 AP | 错词平均 AP |
|---|---:|---:|---:|---:|
| CLIP Text | 0.7714 | −0.0320 | 0.3288 | 0.2526 |
| MPNet | 0.7714 | 0.2366 | 0.3410 | 0.2517 |
| RoBERTa | 0.7143 | 0.1468 | 0.3347 | 0.2548 |
| Llama 3 8B Instruct | 0.8857 | 0.1908 | 0.2782 | 0.2575 |

前两列采用包含物体名的提示，检索列采用通用物体提示。各列的实验单位不同。榛子只有 6 对距离，48 类有 1,128 对距离，检索按 72 个物体与查询词组合等权平均。详见 [结果示例](examples/)。

## 脚本顺序与输入输出

所有命令从仓库根目录运行。旧实验的 28 至 31 号保留原编号。32 至 36 号是整理时添加的编号。

| 脚本 | 用途 | 输入 → 主要输出 |
|---|---|---|
| [pack_hazelnut_rsa.py](scripts/pack_hazelnut_rsa.py) | 按文件名排序，选 20 张正常图和每类前 5 张异常图，核对掩码 | MVTec AD 目录或 ZIP → 带时间戳目录中的 60 个 PNG 文件打包为 ZIP |
| [hazelnut_rsa.py](scripts/hazelnut_rsa.py) | DINOv2 与 CLIP 的 ONNX 试验，计算四种原始与残差组合，逐张删除异常图检查敏感性 | 榛子包与模型，或已存特征 → features.npz（提取时）、rsa.csv、six_pairs.csv、leave_one_image_out.csv |
| [28_compare_text_encoders_rsa.py](scripts/28_compare_text_encoders_rsa.py) | 固定榛子视觉特征，对照三种文本模型，比较每类图片数与类别子集 | 试验特征 → 各模型 text_vectors.npy、rsa.csv、images_per_class.csv、class_subsets.csv |
| [29_export_mvtec_visual_features.py](scripts/29_export_mvtec_visual_features.py) | 检查 15 种物体的图像和 GT，用 DINOv2 提取区域与正常参考向量 | MVTecAD → visual_features_29.npz |
| [30_mvtec_rsa.py](scripts/30_mvtec_rsa.py) | 48 个原始标签的图文距离矩阵、Spearman、Pearson、正向置换检验及 48/34/24/10 类抽样 | 29 的特征及各文本模型或其缓存 → 每个模型的 rdms.npz、text_vectors.npz、rsa.csv、class_subsets.csv |
| [31_llama3_rsa_offline.py](scripts/31_llama3_rsa_offline.py) | 从 Meta 原始单分片权重提取 137 个提示的最后内容 token，调用 30 计算统计 | 29 的特征及本机原始权重 → llama 子目录和 checkpoint.json |
| [32_hazelnut_four_encoders.py](scripts/32_hazelnut_four_encoders.py) | 回到最初 20 张异常图，按五句原文精确匹配 Llama 向量，四模型复算 | 榛子特征、28 的向量、31 的文本缓存 → model_comparison.csv、six_pairs.csv |
| [33_retrieve_hole.py](scripts/33_retrieve_hole.py) | 地毯、榛子、木板轮流留出，用其他两种物体的孔洞视觉原型检索 | 29 的特征 → hole_retrieval.csv |
| [34_visual_split_half.py](scripts/34_visual_split_half.py) | 每个物体与缺陷组合内随机分半，重复 200 次，比较两份视觉矩阵 | 29 的特征 → split_half.csv、summary.csv |
| [35_label_rsa.py](scripts/35_label_rsa.py) | 34 个单物体与 14 个多物体标签分组，并给每个标签算组内和全体相关 | 29 的特征及四份 rdms.npz → mvtec48_label_rsa.xlsx |
| [36_heldout_text_retrieval.py](scripts/36_heldout_text_retrieval.py) | 留出测试物体与同名缺陷，按参考类别的相对距离排序检索区域，做错词对照 | 29 的特征及四份 rdms.npz → by_query.csv、summary.csv |

## 用历史缓存复算

供已持有本地特征缓存的使用者使用。将配套缓存包解压在仓库根目录，确保存在 local_cache/features.npz。缓存中包含原始榛子特征、固定顺序的 MPNet 和 RoBERTa 五句向量、全量视觉特征及四种编码器的 137 句向量。缓存按实验版本配套使用。

```bash
python -m pip install -r requirements.txt
python scripts/hazelnut_rsa.py --features local_cache/features.npz --out outputs/pilot
python scripts/28_compare_text_encoders_rsa.py --features local_cache/features.npz --cache local_cache/hazelnut --out outputs/rsa28
python scripts/30_mvtec_rsa.py --features local_cache/visual_features_29.npz --vectors-dir local_cache --models clip mpnet roberta llama
python scripts/32_hazelnut_four_encoders.py --features local_cache/features.npz
python scripts/33_retrieve_hole.py --features local_cache/visual_features_29.npz
python scripts/34_visual_split_half.py --features local_cache/visual_features_29.npz
python scripts/35_label_rsa.py --features local_cache/visual_features_29.npz
python scripts/36_heldout_text_retrieval.py --features local_cache/visual_features_29.npz
```

## 从原始数据运行

使用 Python 3.10 或以上，准备与显卡匹配的 PyTorch。模型推理的额外依赖见 [requirements-models.txt](requirements-models.txt)。可逐项用 `python scripts/脚本名.py --help` 检查参数。图像根目录应直接包含 hazelnut、bottle、carpet 等 15 个子目录。

### 榛子试验

取得 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)，按原目录保存。在 models/pilot 下放置三个文件，保持原名。

- [DINOv2-base 的 model.onnx](https://huggingface.co/Xenova/dinov2-base/resolve/main/onnx/model.onnx)
- [CLIP 的 text_model.onnx](https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model.onnx)
- [CLIP 的 tokenizer.json](https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/tokenizer.json)

```bash
python -m pip install -r requirements-models.txt
python scripts/pack_hazelnut_rsa.py MVTecAD --out data
```

将打包命令打印的 ZIP 路径填入下一条命令的 --input。以下用 TIMESTAMP 表示该次生成的时间戳。

```bash
python scripts/hazelnut_rsa.py --input data/hazelnut_rsa_TIMESTAMP/hazelnut_rsa_01.zip --models models/pilot --out outputs/pilot
python scripts/28_compare_text_encoders_rsa.py --features outputs/pilot/features.npz --models clip mpnet roberta --out outputs/rsa28
```

### 完整 MVTec AD 与四模型对照

```bash
python scripts/29_export_mvtec_visual_features.py --data MVTecAD --inspect
python scripts/29_export_mvtec_visual_features.py --data MVTecAD --model facebook/dinov2-base
python scripts/30_mvtec_rsa.py --models clip mpnet roberta
python scripts/31_llama3_rsa_offline.py --source models/Meta-Llama-3-8B-Instruct --out outputs/mvtec_rsa/rsa30
python scripts/32_hazelnut_four_encoders.py
python scripts/33_retrieve_hole.py
python scripts/34_visual_split_half.py
python scripts/35_label_rsa.py
python scripts/36_heldout_text_retrieval.py
```

- 28 与 30 的 --mpnet、--roberta 可以指定本地模型目录，30 的 --clip 同理。MPNet 取有效 token 的均值，RoBERTa 排除特殊 token 后取均值，CLIP 取投影向量。
- 28 和 30 保留了早期备选的 Hugging Face Llama 3.2 1B 接口。表中的 Llama 结果来自 **31 的 Meta-Llama-3-8B-Instruct**。复现时请按命令显式指定模型列表。31 依赖同目录的 30，要求 CUDA、params.json、tokenizer.model 和 consolidated.00.pth。历史运行使用 FP32，显存较少时脚本会选 BF16，可能引入数值差异。
- 若服务器已有旧版 31 的结果目录，可将其中的 llama 子目录放入 outputs/mvtec_rsa/rsa30，或对 32 用 --llama 指向 text_vectors.npz。35 和 36 的 --rdms 要指向包含四个模型子目录的父目录。

## 怎么读这些结果

1. 视觉端将整图缩放至 224×224，按 GT 覆盖面积对 16×16 局部 token 加权。对每张异常图，把同样的位置权重应用到同类正常图，各自归一化再取均值作为正常参考。两边相减，先按物体与缺陷求均值，再让具有同一标签的不同物体等权。正常图之间没有做姿态配准。
2. 文本端用异常提示的单位向量减去基础提示的单位向量。两侧分别算 1 − 余弦相似度，取距离矩阵严格上三角计算相关。32 的 raw_text_rho 和 residual_text_rho 共用视觉残差。exact_p_positive 为双残差正向相关的单侧置换 p 值，四标签共 24 种排列。它没有检验两个模型之间的差值。
3. 30 对全体标签随机置换 4,999 次，另对单物体标签做物体内置换。随机抽取 34 类与固定的 34 个单物体标签对应不同问题。34 只测视觉排序的分半可靠性，默认种子 42，中位数约 0.9558。
4. 33 的查询来自其他物体的孔洞图。36 的查询来自文本，使用 generic_res 和其他已标注缺陷作参照。对每个候选区域和查询词，分别求到参考缺陷的距离排名，两份排名的 Spearman 用于打分。留出范围按同名标签确定，近义词仍可能保留。牙刷仅有一个缺陷标签，无法计算同物体错词对照，故剔除。错词评分始终沿用原查询的正例。
5. 32、33、36 根据历史 recompute.py、retrieve_hole.py、retrieve.py 整理，改为直接读取上游输出。34、35 由当时临时分析整理。榛子脚本增加缓存入口，31 的默认目录改为仓库相对路径。缓存路径下的历史 CSV、逐标签数值和分半统计已核对。此次整理未重新用 GPU 加载模型或从原图全量提取。

## GitHub 提交范围

提交 scripts、examples、README.md、两个 requirements 文件和 .gitignore。数据、模型、历史缓存和运行输出保留在本地。公开仓库使用者可以按上面的原始数据步骤运行。仓库覆盖已完成的 MVTec AD 实验，Real-IAD 和 MVTec AD 2 的下载准备不计入上述结果。
