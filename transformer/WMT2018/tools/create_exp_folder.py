"""实验目录管理：为每次训练/预测创建独立目录，避免权重文件相互覆盖。

目录结构：
    run/train/exp[/exp1/exp2...]/weights/   —— 训练权重
    run/predict/exp[/exp1/exp2...]/         —— 预测输出
每次调用都找第一个还不存在的 expN 目录新建，因此历史实验不会被覆盖。
"""
import os


def _next_exp_folder(base_dir, with_weights=False):
    """在 base_dir 下新建下一个可用的 expN 目录，返回其路径。

    Args:
        base_dir: 实验根目录，如 'run/train'。
        with_weights: 是否同时在其下创建 weights 子目录。

    Returns:
        exp 目录路径；with_weights=True 时返回 (exp 目录, weights 目录)。
    """
    os.makedirs(base_dir, exist_ok=True)

    # 第一个用 exp，之后依次找 exp1、exp2……直到遇到不存在的名字
    exp_folder = os.path.join(base_dir, "exp")
    i = 1
    while os.path.exists(exp_folder):
        exp_folder = os.path.join(base_dir, f"exp{i}")
        i += 1
    os.makedirs(exp_folder)

    if not with_weights:
        return exp_folder

    weights_folder = os.path.join(exp_folder, "weights")
    os.makedirs(weights_folder)
    return exp_folder, weights_folder


def create_exp_folder():
    """为一次训练创建实验目录，返回 (exp 目录, weights 目录)。"""
    return _next_exp_folder(os.path.join("run", "train"), with_weights=True)


def create_val_exp_folder():
    """为一次预测创建实验目录，返回 exp 目录。"""
    return _next_exp_folder(os.path.join("run", "predict"))
