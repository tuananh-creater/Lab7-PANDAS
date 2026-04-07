import pandas as pd
import numpy as np

df = pd.read_csv("diem_sinhvien.csv")
print("bai 1")
print(df.head())
print(df.tail())
print(df.info())
print(df.describe())

#bai 2
df["DiemTB"] = 0.2 * df["DiemQT"] + 0.3 * df["DiemGK"] + 0.5 * df["DiemCK"]
print("bai 2")
print(df[["MaSV", "HoTen", "DiemTB"]].head())

#bai 3
def xep_loai(diem):
    if diem >= 8.5:
        return "A"
    elif diem >= 7.0:
        return "B"
    elif diem >= 5.5:
        return "C"
    elif diem >= 4.0:
        return "D"
    else:
        return "F"
    
df["XepLoai"] = df["DiemTB"].apply(xep_loai)
print("bai 3")
print(df[["HoTen", "DiemTB", "XepLoai"]].head())    

#bai 4
print("bai 4")
print("trung binh:", df["DiemTB"].mean())
print("lon nhat:", df["DiemTB"].max())
print("nho nhat:", df["DiemTB"].min())
print("do lech chuan:", df["DiemTB"].std())

#bai 5
print("bai 5")
print(df["GioiTinh"].value_counts())
print(df["Lop"].value_counts())
print(df["ChuyenNganh"].value_counts())
print(df["XepLoai"].value_counts())

#bai 6
print("bai 6")
tb_theo_lop = df.groupby("Lop")["DiemTB"].mean()
print(tb_theo_lop)

#bai 7
print("bai 7")
tb_theo_gt = df.groupby("GioiTinh")["DiemTB"].mean()
print(tb_theo_gt)

#bai 8
print("bai 8")
tonghop = df.groupby("Lop")["DiemTB"].agg(["count", "mean", "max", "min"])
print(tonghop)


#bai 9
print("bai 9")
baocao = df.groupby(["Lop", "GioiTinh"])["DiemTB"].agg(
    SoLuong="count",
    TrungBinh="mean",
    CaoNhat="max",
    ThapNhat="min"
)
print(baocao)

#bai 10
print("bai 10")
pivot1 = pd.pivot_table(
    df,
    index="Lop",
    columns="XepLoai",
    values="MaSV",
    aggfunc="count",
    fill_value=0
)
print(pivot1)


#bai 11
print("bai 11")
bang_cheo = pd.crosstab(df["Lop"], df["GioiTinh"])
print(bang_cheo)


#bai 12
print("bai 12")
bins = [0, 5, 7, 8.5, 10]
labels = ["<5", "5-6.9", "7-8.4", ">=8.5"]

df["NhomDiem"] = pd.cut(
    df["DiemTB"],
    bins=bins,
    labels=labels,
    right=False
)
print(pd.crosstab(df["Lop"], df["NhomDiem"]))


#bai 13
print("bai 13")
df["XepHangTrongLop"] = df.groupby("Lop")["DiemTB"].rank(
    ascending=False,
    method="dense"
)
print(
    df[["HoTen", "Lop", "DiemTB", "XepHangTrongLop"]]
    .sort_values(["Lop", "XepHangTrongLop"])
)

#bai 14
print("bai 14")
idx = df.groupby("Lop")["DiemTB"].idxmax()
sv_max = df.loc[idx, ["HoTen", "Lop", "DiemTB"]]
print(sv_max)


#bai 15
print("bai 15")
df["KetQua"] = np.where(df["DiemTB"] >= 4.0, "Do", "Truot")

so_luong = pd.crosstab(df["Lop"], df["KetQua"])
print(so_luong)


#bai 16
print("bai 16")
tong_hop_cn = df.groupby("ChuyenNganh").agg(
    SoSinhVien=("MaSV", "count"),
    DiemTrungBinh=("DiemTB", "mean")
)

tyle_ab = df[df["XepLoai"].isin(["A", "B"])].groupby("ChuyenNganh")["MaSV"].count()

tong_hop_cn["SoDatAB"] = tyle_ab
tong_hop_cn["SoDatAB"] = tong_hop_cn["SoDatAB"].fillna(0)
tong_hop_cn["TyLeDatAB"] = tong_hop_cn["SoDatAB"] / tong_hop_cn["SoSinhVien"] * 100

print(tong_hop_cn.round(2))


