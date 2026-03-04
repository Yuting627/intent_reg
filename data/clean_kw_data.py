import pandas as pd
import sys

config_path = r'E:\project\欧莱雅\data\config'
brand_df = pd.read_excel(config_path + '/brand_mapping_20260114.xlsx')
category_kw_df = pd.read_excel(config_path + '/revise_segment_kw.xlsx')
mapping_category_df = pd.read_excel(config_path + '/Category_mapping_20250304.xlsx', skiprows=[0])

kw_intent_df = []
for col in ['品牌名称_英', '品牌名称_中']:
    kw_df = brand_df[[col]].rename({col: "keywords"}, axis=1)
    kw_df['intent'] = "brand"
    kw_df = kw_df.drop_duplicates()
    kw_intent_df.append(kw_df)

for col in ['manufacturer_region']:
    kw_df = brand_df[[col]].rename({col: "keywords"}, axis=1)
    kw_df['intent'] = "region"
    kw_df = kw_df.drop_duplicates()
    kw_intent_df.append(kw_df)

for col in ['Keywords']:
    kw_df = category_kw_df[[col]].rename({col: "keywords"}, axis=1)
    kw_df['intent'] = "category"
    kw_intent_df.append(kw_df)

for col in ['一级类目名称', '二级类目名称', '三级类目名称']:
    kw_df = mapping_category_df[[col]].rename({col: "keywords"}, axis=1)
    kw_df['intent'] = "category"
    kw_intent_df.append(kw_df)
kw_intent_df = pd.concat(kw_intent_df, axis=0)
kw_intent_df = kw_intent_df.drop_duplicates()
kw_intent_df.to_excel("./data/kw_intent_df.xlsx", index=None)

df = pd.read_pickle(config_path + r'\report\raw_data_update\loreal_report.pkl')
df = df[df['BEAUTY or NONBEAUTY'] == 'BEAUTY']
df['rank'] = df.groupby(['年份', '月份'])['销售额'].rank(ascending=False, method="first")
df[df['rank'] <= 200]['商品名称'].nunique()
df['content'] = df[['品牌名称_英', '品牌名称_中', '一级类目名称', '二级类目名称', '三级类目名称', '货号', '商品名称',
                    'manufacturer_region', 'Market_Division']].fillna("").astype(str).sum(axis=1)
df[df['rank'] <= 300].drop_duplicates("商品ID")[['商品ID', 'content']].to_excel("./data/product_embedding.xlsx",
                                                                                index=None)
