#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
beauty_file = "双十一淘宝美妆数据.csv"
lipstick_file = "lipstick口红数据集.csv"


# In[29]:


output_dir = "可视化结果"
os.makedirs(output_dir, exist_ok=True)
import pandas as pd
import os
def read_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在，请检查路径：{file_path}")

    try:
        return pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="gbk")


# In[31]:


#从字符串里提取数字
def extract_number(x):
    if pd.isna(x):
        return np.nan
    x = str(x).replace(",", "").replace("￥", "").replace("¥", "")
    nums = re.findall(r"\d+\.?\d*", x)
    if len(nums) == 0:
        return np.nan
    return float(nums[0])


# In[33]:


#清洗文本中的不合法格式，如换行 空格等
def clean_text(x):
    if pd.isna(x):
        return ""
    x = str(x)
    x = x.replace("\n", " ")
    x = x.replace("\r", " ")
    x = re.sub(r"\s+", " ", x)
    return x.strip()


# In[34]:


#清晰美妆护肤数据
def clean_beauty_data(df):
    df = df.copy()
    rename_dict = {
        "店名": "shop",
        "商品标题": "title",
        "销量": "sale_count",
        "评论数": "comment_count",
        "价格": "price"
    }
    df.rename(columns=rename_dict, inplace=True)
    keep_cols = []
    for col in ["update_time", "id", "title", "price", "sale_count", "comment_count", "shop"]:
         if col in df.columns:
            keep_cols.append(col)
    df = df[keep_cols]
    df["title"] = df["title"].apply(clean_text)
    df["shop"] = df["shop"].apply(clean_text)

    # 数值清洗
    df["price"] = df["price"].apply(extract_number)
    df["sale_count"] = df["sale_count"].apply(extract_number)

    if "comment_count" in df.columns:
        df["comment_count"] = df["comment_count"].apply(extract_number)
    else:
        df["comment_count"] = 0

    # 增加数据来源和商品类别
    df["source"] = "淘宝双十一美妆数据"
    df["category"] = "护肤品"

    return df


# In[35]:


#清洗口红数据
def clean_lipstick_data(df):
    df = df.copy()
    rename_dict = {
        "商品名称": "title",
        "标题": "title",
        "价格": "price",
        "付款人数": "deal",
        "店铺": "shop",
        "地区": "location"
    }
    df.rename(columns=rename_dict, inplace=True)
    need_cols = ["title", "price", "deal", "shop", "location"]
    for col in need_cols:
        if col not in df.columns:
            df[col] = np.nan

    df = df[need_cols]
    df["title"] = df["title"].apply(clean_text)
    df["shop"] = df["shop"].apply(clean_text)
    df["location"] = df["location"].apply(clean_text)
    df["price"] = df["price"].apply(extract_number)
    df["sale_count"] = df["deal"].apply(extract_number)
    df["comment_count"] = 0
    df["source"] = "口红数据"
    df["category"] = "口红"
    return df[["title", "price", "sale_count", "comment_count", "shop", "location", "source", "category"]]


# In[36]:


brand_keywords = [
    "自然堂", "CHANDO", "MAC", "魅可", "纪梵希", "givenchy", "娇兰", "guerlain",
    "兰蔻", "lancome", "雅诗兰黛", "esteelauder", "迪奥", "Dior", "香奈儿",
    "Chanel", "圣罗兰", "YSL", "欧莱雅", "L'Oreal", "美宝莲", "Maybelline",
    "完美日记", "花西子", "珀莱雅", "百雀羚", "资生堂", "SK-II", "玉兰油", "OLAY"
]

experience_keywords = [
    "保湿", "滋润", "补水", "清爽", "控油", "修护", "紧致", "美白", "淡化",
    "持久", "不脱妆", "显白", "哑光", "丝绒", "水润", "轻薄", "服帖",
    "温和", "舒缓", "敏感肌", "深层清洁", "柔肤", "活泉", "精华", "面膜"
]

price_sensitive_keywords = [
    "促销", "预售", "优惠", "特价", "买一送一", "折扣", "套装", "大促",
    "双十一", "限时", "满减", "包邮", "赠品"
]


# In[37]:


#根据商品标题和店铺名识别品牌
def detect_brand(row):
    text = clean_text(row.get("title", "")) + " " + clean_text(row.get("shop", ""))
    for brand in brand_keywords:
        if brand.lower() in text.lower():
            return brand
    shop = clean_text(row.get("shop", ""))
    if shop != "":
        shop = shop.replace("官方旗舰店", "").replace("旗舰店", "").replace("专营店", "")
        return shop[:8]
    return "未知品牌"


# In[39]:


def has_keyword(text, keywords):
    text = clean_text(text)
    for kw in keywords:
        if kw.lower() in text.lower():
            return 1
    return 0
def get_price_level(price):
    if pd.isna(price):
        return "未知"
    elif price < 50:
        return "低价位：50元以下"
    elif price < 100:
        return "中低价位：50-100元"
    elif price < 200:
        return "中价位：100-200元"
    elif price < 400:
        return "中高价位：200-400元"
    else:
        return "高价位：400元以上"


# In[40]:


def add_features(df):
    df = df.copy()
    df["brand"] = df.apply(detect_brand, axis=1)
    df["experience_flag"] = df["title"].apply(lambda x: has_keyword(x, experience_keywords))
    df["price_flag"] = df["title"].apply(lambda x: has_keyword(x, price_sensitive_keywords))
    df["official_flag"] = df["shop"].apply(
        lambda x: 1 if ("官方" in clean_text(x) or "旗舰店" in clean_text(x)) else 0
    )

    df["price_level"] = df["price"].apply(get_price_level)
    df["sale_count"] = df["sale_count"].fillna(0)
    max_sale = df["sale_count"].max()
    if max_sale > 0:
        df["popularity_score"] = df["sale_count"] / max_sale
    else:
        df["popularity_score"] = 0
    return df


# In[42]:


def calculate_factor_weight(df):
    result = {}
    brand_score = df.groupby("brand")["sale_count"].sum().sort_values(ascending=False).head(10).sum()
    brand_score = brand_score / df["sale_count"].sum()
    exp_score = df[df["experience_flag"] == 1]["sale_count"].sum() / df["sale_count"].sum()
    price_df = df[
        (df["price_flag"] == 1) |
        (df["price_level"].isin(["低价位：50元以下", "中低价位：50-100元", "中价位：100-200元"]))
    ]
    price_score = price_df["sale_count"].sum() / df["sale_count"].sum()
    threshold = df["sale_count"].quantile(0.8)
    popularity_score = df[df["sale_count"] >= threshold]["sale_count"].sum() / df["sale_count"].sum()

    result["品牌因素"] = brand_score
    result["体验感因素"] = exp_score
    result["价格因素"] = price_score
    result["购买人数因素"] = popularity_score
    total = sum(result.values())
    for k in result:
        result[k] = result[k] / total * 100
    return pd.DataFrame({
        "factor": list(result.keys()),
        "weight": list(result.values())
    })


# In[43]:


def plot_price_sale_line(df):
    order = [
        "低价位：50元以下",
        "中低价位：50-100元",
        "中价位：100-200元",
        "中高价位：200-400元",
        "高价位：400元以上"
    ]

    temp = df.groupby(["category", "price_level"])["sale_count"].mean().reset_index()
    temp["price_level"] = pd.Categorical(temp["price_level"], categories=order, ordered=True)
    temp = temp.sort_values("price_level")

    plt.figure(figsize=(10, 6))

    for category in temp["category"].unique():
        data = temp[temp["category"] == category]
        plt.plot(data["price_level"], data["sale_count"], marker="o", label=category)

    plt.title("不同价格区间下口红与护肤品的平均销量对比")
    plt.xlabel("价格区间")
    plt.ylabel("平均销量 / 平均付款人数")
    plt.xticks(rotation=30)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/01_价格区间与销量折线图.png", dpi=300)
    plt.show()


# In[44]:


def plot_factor_pie(weight_df):
    plt.figure(figsize=(8, 8))
    plt.pie(
        weight_df["weight"],
        labels=weight_df["factor"],
        autopct="%.1f%%",
        startangle=90
    )
    plt.title("口红与护肤品消费决策因素权重比较")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/02_消费决策因素权重饼图.png", dpi=300)
    plt.show()


# In[45]:


def plot_top_brand_bar(df):
    temp = df.groupby("brand")["sale_count"].sum().sort_values(ascending=False).head(10)

    plt.figure(figsize=(10, 6))
    plt.bar(temp.index, temp.values)
    plt.title("销量排名前十的品牌")
    plt.xlabel("品牌")
    plt.ylabel("总销量 / 总付款人数")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/03_品牌销量柱状图.png", dpi=300)
    plt.show()


# In[46]:


def plot_category_factor_bar(df):
    result = []
    for category in df["category"].unique():
        sub = df[df["category"] == category]

        total_sale = sub["sale_count"].sum()

        brand_ratio = sub[sub["official_flag"] == 1]["sale_count"].sum() / total_sale * 100
        exp_ratio = sub[sub["experience_flag"] == 1]["sale_count"].sum() / total_sale * 100
        price_ratio = sub[sub["price_flag"] == 1]["sale_count"].sum() / total_sale * 100

        result.append([category, "品牌因素", brand_ratio])
        result.append([category, "体验感因素", exp_ratio])
        result.append([category, "价格因素", price_ratio])

    temp = pd.DataFrame(result, columns=["category", "factor", "ratio"])

    pivot = temp.pivot(index="factor", columns="category", values="ratio")

    pivot.plot(kind="bar", figsize=(9, 6))

    plt.title("口红与护肤品消费关注因素对比")
    plt.xlabel("消费因素")
    plt.ylabel("销量占比 / %")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/04_口红护肤品因素对比柱状图.png", dpi=300)
    plt.show()


# In[47]:


def plot_price_scatter(df):
    plt.figure(figsize=(9, 6))

    for category in df["category"].unique():
        sub = df[df["category"] == category]
        plt.scatter(sub["price"], sub["sale_count"], alpha=0.6, label=category)

    plt.title("价格与销量关系散点图")
    plt.xlabel("价格")
    plt.ylabel("销量 / 付款人数")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/05_价格与销量散点图.png", dpi=300)
    plt.show()


# In[48]:


if __name__ == "__main__":

    # 读取数据
    beauty_raw = read_data(beauty_file)
    lipstick_raw = read_data(lipstick_file)

    print("美妆数据原始形状：", beauty_raw.shape)
    print("口红数据原始形状：", lipstick_raw.shape)

    # 清洗数据
    beauty_clean = clean_beauty_data(beauty_raw)
    lipstick_clean = clean_lipstick_data(lipstick_raw)

    # 合并数据
    data = pd.concat([beauty_clean, lipstick_clean], ignore_index=True)

    # 删除缺失值和异常值
    data = data.dropna(subset=["title", "price", "sale_count"])
    data = data[data["price"] > 0]
    data = data[data["sale_count"] >= 0]

    # 添加特征
    data = add_features(data)


# In[50]:


data.to_excel("清洗后的口红与护肤品数据.xlsx", index=False)
print("\n清洗后数据形状：", data.shape)
print("\n清洗后数据前5行：")
print(data.head())


# In[52]:


# 描述性统计
print("\n不同类别商品的价格和销量统计：")
print(data.groupby("category")[["price", "sale_count"]].describe())

   # 计算因素权重
weight_df = calculate_factor_weight(data)
weight_df.to_excel("消费决策因素权重结果.xlsx", index=False)

print("\n消费决策因素权重：")
print(weight_df)
   # 可视化
plot_price_sale_line(data)
plot_factor_pie(weight_df)
plot_top_brand_bar(data)
plot_category_factor_bar(data)
plot_price_scatter(data)
print("\n分析完成！")
print("已生成：清洗后的口红与护肤品数据.xlsx")
print("已生成：消费决策因素权重结果.xlsx")
print(f"图表已保存到文件夹：{output_dir}")

