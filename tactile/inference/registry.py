"""按 configs/models.yaml 创建检测模型。

配置文件里每一项是一个模型：class 是完整的类路径，其余字段原样传给构造函数。
这样以后加一个新模型只需要改 yaml，不用改网页代码。
"""

import importlib
import logging
import os

import yaml

from tactile.io.paths import REPO_ROOT

logger = logging.getLogger("tactile.inference")

DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "models.yaml")


def load_config(config_path=None):
    """读模型配置文件（默认 configs/models.yaml）。"""
    path = config_path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_models(config_path=None):
    """返回配置里所有模型的名字（保持 yaml 里的顺序）。"""
    return list(load_config(config_path).keys())


def create_model(name, config_path=None):
    """按名字创建模型对象。

    :param name: configs/models.yaml 里的键。
    :param config_path: 可选，用别的配置文件（测试用）。
    :return: TactileModel 子类实例。
    """
    config = load_config(config_path)
    if name not in config:
        raise KeyError("配置里没有模型 {}，可选：{}".format(name, list(config.keys())))

    entry = dict(config[name])
    class_path = entry.pop("class", None)
    if not class_path:
        raise ValueError("模型 {} 缺少 class 字段".format(name))

    module_name, _, class_name = class_path.rpartition(".")
    if not module_name:
        raise ValueError("class 要写成 模块.类名，收到：{}".format(class_path))

    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    logger.info("创建模型 %s：%s", name, class_path)
    return model_class(name=name, **entry)
