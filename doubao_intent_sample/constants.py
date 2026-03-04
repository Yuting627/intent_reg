# -*- coding: utf-8 -*-
"""豆包意图样本模块常量与默认配置。"""
from pathlib import Path

# 项目根目录（假定本包在 intent_recog/doubao_intent_sample/）
ROOT = Path(__file__).resolve().parent.parent

# 导出的对话/样本 JSON 路径
OUTPUT_JSON_PATH = ROOT / "data" / "doubao_intent_samples.json"

# 意图训练样本汇总文件（豆包生成的样本会合并到此文件）
INTENT_SAMPLE_JSON_PATH = ROOT / "data" / "intent_sample.json"

# 生成意图样本的默认提示词（可通过传入参数覆盖，但默认用此条调用 API）
# 使用普通字符串，避免内容中的 {} 被 f-string 当作占位符
DEFAULT_PROMPT = """你是意图识别样本生成专家。用户的范围是美妆产品专家，想了解得物二级市场的分析员，现在站在用户的角度生成以下意图的训练样本，用户想要关注二级市场现状，概况，明细，涵盖要全面，本品和竞品销售现状
我现在需要为【意图识别】生成训练样本，要求：
1. 每条是真实用户口语，简短自然，像真人说的话
2. 不要格式、不要解释、不要序号
3. 只输出纯文本，一行一条
4. 覆盖不同表达方式：正常、简略、啰嗦、带错别字都可以，
5. 英文样本要尽量多，中文样本要尽量少，英文样本和中文样本要尽量平衡

已知意图列表：
- 美妆品牌（欧莱雅等，多生成一些国产品牌，小众品牌的销售情况，销售趋势）
- 美妆品类（护肤水乳，精华，防晒，香水，彩妆，口红,眼影，粉底，遮瑕，水乳，洗发水，护发素，染发造型产品，身体护理，免洗喷雾，护发精油等，多罗列各个品类的细分和别称特性和销售情况，销售趋势）
- 美妆产品（多罗列一些小众美妆热门产品名称货号和别称，大牌产品名称和别称，涵盖各个品类，多生成一些国产品牌，小众品牌产品，和销售情况，销售趋势）
- 美妆二级市场（美妆二级市场，得物平台美妆品类，其他二手平台美妆品类等，销售情况，销售趋势）
- 未知意图

以下为一些已知的主要品牌英文：
 YVES SAINT LAURENT 
 CHANEL 
 CHRISTIAN DIOR 
 ESTEE LAUDER 
 SK-II 
 LANCÔME 
 GUCCI 
 LA MER 
 GIORGIO ARMANI 
 HELENA RUBINSTEIN 
 VERSACE 
 FLOWER KNOWS 
 HERMES 
 TOM FORD 
 BVLGARI 
 MAC 
 L'ORÉAL PARIS 
 CLARINS 
 NARS 
 KIEHL'S 
 PROYA 
 THE WHOO 
 GIVENCHY 
 CLE DE PEAU BEAUTE 
 MGP 
 GUYU 
 GUERLAIN 
 SHISEIDO 
 JO MALONE 
 STYLENANDA 3CE 


请为每个意图生成 30 条训练样本，并导出为json格式[{"intent": "意图名", "text": "样本1"}, {"intent": "意图名", "text": "样本2"}, ...]，保证样本的多样性和全面性，涵盖要全面，本品和竞品销售现状"""

