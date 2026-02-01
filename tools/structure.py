import os

# ===============================
# 1. 计算“上一级目录”作为项目根目录
# ===============================
current_dir = os.getcwd()
parent_dir = os.path.dirname(current_dir)

print(f"📁 当前目录: {current_dir}")
print(f"📁 项目将生成在上一级目录: {parent_dir}")

# ===============================
# 2. 定义项目结构（相对路径）
# ===============================
structure = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "models",
    "results/figures",
    "results/errors"
]

files = [
    "src/__init__.py",
    "src/data_loader.py",
    "src/features.py",
    "src/trainer.py",
    "src/utils.py",
    "requirements.txt",
    "README.md",
    "notebooks/01_eda_distribution.ipynb",
    "notebooks/02_graph_feature_extract.ipynb",
    "notebooks/03_xgboost_training.ipynb"
]

def create_project(base_dir):
    # ===============================
    # 3. 创建目录
    # ===============================
    for folder in structure:
        folder_path = os.path.join(base_dir, folder)
        os.makedirs(folder_path, exist_ok=True)
        print(f"Created directory: {folder_path}")

    # ===============================
    # 4. 创建文件
    # ===============================
    for file in files:
        file_path = os.path.join(base_dir, file)
        if not os.path.exists(file_path):
            with open(file_path, "w") as f:
                pass
            print(f"Created file: {file_path}")
        else:
            print(f"File already exists: {file_path}")

if __name__ == "__main__":
    create_project(parent_dir)
    print("\n✅ 项目结构已在【上一级目录】成功创建！")
