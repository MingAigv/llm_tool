# pip install huggingface_hub
from huggingface_hub import snapshot_download
import os
HF_Key = os.getenv("HF_KEY")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def download_hf_model(repo_id, local_dir):
    """
    下载整个模型仓库到指定目录
    :param repo_id: Hugging Face 仓库名，如 "BAAI/bge-small-zh-v1.5"
    :param local_dir: 本地存放路径
    """
    if not os.path.exists(local_dir):
        os.makedirs(local_dir)

    print(f"开始下载模型 {repo_id} 到 {local_dir}...")

    # snapshot_download 会下载仓库内所有文件（配置文件、权重、分词器等）
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,  # 建议设为 False，直接物理拷贝文件到目标文件夹
        resume_download=True,  # 支持断点续传
        token=HF_Key , # 如果是私有模型或某些受限模型，需要填入 Token
        max_workers=8  # 增加并行线程数，加快速度
    )
    print("下载完成！")

# 示例：下载你提到的 BGE 模型
download_mode_list = ['BAAI/bge-small-zh-v1.5', 'BAAI/bge-reranker-large']
for llm_name in download_mode_list:
    download_hf_model(llm_name, "D:/llm/Local_model/" + llm_name)
