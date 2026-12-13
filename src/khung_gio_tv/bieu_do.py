"""Ve bieu do cho cau hoi: khung ngay-gio nao co series scripted an khach nhat."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .cau_hinh import CauHinh  # noqa: E402
from .lop_co_so import LoiDuLieu  # noqa: E402
from .phan_tich import (THU_TRONG_TUAN, _bang_khung, _chuan_bi,  # noqa: E402
                        _thanh_danh_sach, loc_pham_vi)

TEN_THU = dict(zip(THU_TRONG_TUAN, ("Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6",
                                    "Thứ 7", "Chủ nhật")))
CUOI_TUAN = ("Saturday", "Sunday")
# Bang mau Okabe-Ito, than thien voi nguoi mu mau
MAU = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#999999")
SO_THE_LOAI_HIEN_THI = 7


def _ten_khung(thu: str, gio: int) -> str:
    """Nhan de doc cua mot khung, vd 'Thứ 2 21h'."""
    return f"{TEN_THU[thu]} {gio}h"


def _luu(hinh, thu_muc_ra: Path, ten: str, dpi: int) -> Path:
    """Luu hinh thanh png trong thu_muc_ra roi dong hinh."""
    tep = thu_muc_ra / ten
    try:
        hinh.savefig(tep, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(hinh)
    return tep


def _kiem_tra_du_lieu(df: pd.DataFrame, cau_hinh: CauHinh) -> None:
    """Bao loi ro rang neu bang rong hoac khong con series nao sau khi loc."""
    if df.empty:
        raise LoiDuLieu("Khong ve duoc bieu do: bang du lieu rong")
    if loc_pham_vi(df, cau_hinh)[0].empty:
        raise LoiDuLieu("Khong ve duoc bieu do: khong con series nao sau khi loc pham vi")


def _ve_nhiet(bang: pd.DataFrame, khung: pd.DataFrame, toi_thieu: int):
    """h1: heatmap vuot troi dieu chinh theo thu va nhom gio."""
    cac_gio = sorted(bang["nhom_gio"].unique())  # bo cac gio khong khung nao du series
    so_series = (khung.groupby(["thu", "nhom_gio"]).size().unstack()
                 .reindex(index=THU_TRONG_TUAN, columns=cac_gio).fillna(0))
    gia_tri = (bang.pivot(index="thu", columns="nhom_gio", values="vuot_troi_dieu_chinh")
               .reindex(index=THU_TRONG_TUAN, columns=cac_gio).to_numpy(dtype=float))
    bien = max(float(np.nanmax(np.abs(gia_tri))), 0.1)  # thang mau doi xung quanh 0

    hinh, truc = plt.subplots(figsize=(max(8, 0.65 * len(cac_gio) + 3), 5))
    bang_mau = plt.get_cmap("RdBu_r").with_extremes(bad="#CCCCCC")
    anh = truc.imshow(np.ma.masked_invalid(gia_tri), cmap=bang_mau, vmin=-bien, vmax=bien,
                      aspect="auto")
    for i, thu in enumerate(THU_TRONG_TUAN):
        for j, gio in enumerate(cac_gio):
            n = int(so_series.loc[thu, gio])
            if n:
                dam = abs(gia_tri[i, j]) > 0.6 * bien  # NaN cho ket qua False
                truc.text(j, i, str(n), ha="center", va="center", fontsize=8,
                          color="white" if dam else "black")
    truc.set_xticks(range(len(cac_gio)), [f"{g}h" for g in cac_gio])
    truc.set_yticks(range(len(THU_TRONG_TUAN)), [TEN_THU[t] for t in THU_TRONG_TUAN])
    truc.set_xlabel("Nhóm giờ phát sóng (giờ)")
    truc.set_ylabel("Thứ trong tuần")
    truc.set_title("Điểm IMDb vượt trội sau điều chỉnh theo khung\n"
                   f"Số trong ô: số series; ô xám: dưới {toi_thieu} series; "
                   "ẩn các giờ không khung nào đủ")
    hinh.colorbar(anh, ax=truc, label="Vượt trội điều chỉnh (điểm IMDb)")
    return hinh


def _ve_tho_va_dieu_chinh(top: pd.DataFrame):
    """h2: dumbbell so sanh vuot troi tho va dieu chinh."""
    hinh, truc = plt.subplots(figsize=(9, 0.5 * len(top) + 2))
    y = np.arange(len(top))
    truc.hlines(y, top["vuot_troi_tho"], top["vuot_troi_dieu_chinh"], color="#999999")
    truc.scatter(top["vuot_troi_tho"], y, s=170, facecolors="none",
                 edgecolors=MAU[1], linewidths=2, label="Thô", zorder=3)
    truc.scatter(top["vuot_troi_dieu_chinh"], y, color=MAU[0], s=45, marker="D",
                 label="Đã điều chỉnh", zorder=3)
    truc.axvline(0, color="black", linewidth=1, linestyle="--")
    truc.set_yticks(y, top["ten"])
    truc.invert_yaxis()
    truc.set_xlabel("Vượt trội so với mốc chung (điểm IMDb)")
    truc.set_ylabel("Khung phát sóng")
    truc.set_title(f"{len(top)} khung dẫn đầu: lợi thế thô còn lại bao nhiêu sau điều chỉnh")
    truc.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return hinh


def _ve_co_cau_mang(top: pd.DataFrame, khung: pd.DataFrame):
    """h3: cot chong 100% ti le loai mang cua tung khung dan dau."""
    dem = pd.crosstab([khung["thu"], khung["nhom_gio"]], khung["loai_mang"])
    dem = dem.reindex(pd.MultiIndex.from_frame(top[["thu", "nhom_gio"]]))
    ti_le = dem.div(dem.sum(axis=1), axis=0) * 100
    hinh, truc = plt.subplots(figsize=(9, 0.5 * len(top) + 2))
    y = np.arange(len(top))
    trai = np.zeros(len(top))
    for i, loai in enumerate(ti_le.columns):
        rong = ti_le[loai].to_numpy()
        truc.barh(y, rong, left=trai, color=MAU[i % len(MAU)], label=str(loai))
        trai += rong
    truc.set_yticks(y, top["ten"])
    truc.invert_yaxis()
    truc.set_xlim(0, 100)
    truc.set_xlabel("Tỉ lệ series (%)")
    truc.set_ylabel("Khung phát sóng")
    truc.set_title(f"Cơ cấu loại mạng của {len(top)} khung dẫn đầu")
    truc.legend(title="Loại mạng", loc="upper left", bbox_to_anchor=(1.01, 1))
    return hinh


def _ve_diem_theo_gio(khung: pd.DataFrame, toi_thieu: int):
    """h4: trung vi va dai Q1-Q3 theo gio, tach ngay thuong va cuoi tuan."""
    du_lieu = khung.assign(cuoi_tuan=khung["thu"].isin(CUOI_TUAN))
    # Series phat nhieu ngay chi tinh mot lan trong moi nhom ngay
    du_lieu = du_lieu.drop_duplicates(["ma_tvmaze", "cuoi_tuan", "nhom_gio"])
    dem = du_lieu.groupby(["cuoi_tuan", "nhom_gio"]).size()
    cac_gio = sorted(dem[dem >= toi_thieu].index.get_level_values("nhom_gio").unique())
    hinh, truc = plt.subplots(figsize=(10, 5))
    for cuoi_tuan, ten, mau, dau in ((False, "Ngày thường (thứ 2–6)", MAU[0], "o"),
                                     (True, "Cuối tuần (thứ 7, CN)", MAU[1], "s")):
        nhom = du_lieu[du_lieu["cuoi_tuan"] == cuoi_tuan].groupby("nhom_gio")["diem_imdb"]
        du = nhom.size() >= toi_thieu
        q = {p: nhom.quantile(p).where(du).reindex(cac_gio).to_numpy(dtype=float)
             for p in (0.25, 0.5, 0.75)}
        truc.plot(cac_gio, q[0.5], color=mau, marker=dau, label=f"{ten}: trung vị")
        truc.fill_between(cac_gio, q[0.25], q[0.75], color=mau, alpha=0.2,
                          label=f"{ten}: Q1–Q3")
    truc.set_xticks(cac_gio, [f"{g}h" for g in cac_gio])
    truc.set_xlabel("Nhóm giờ phát sóng (giờ)")
    truc.set_ylabel("Điểm IMDb (thang 10)")
    truc.set_title(f"Điểm IMDb theo giờ phát (chỉ vẽ giờ có từ {toi_thieu} series)")
    truc.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return hinh


def _ve_diem_va_so_phieu(series: pd.DataFrame, khung: pd.DataFrame, top: pd.DataFrame):
    """h5: phan tan diem va so phieu (truc x log)."""
    khoa = pd.MultiIndex.from_frame(khung[["thu", "nhom_gio"]])
    ma_top = khung.loc[khoa.isin(pd.MultiIndex.from_frame(top[["thu", "nhom_gio"]])),
                       "ma_tvmaze"]
    thuoc_top = series["ma_tvmaze"].isin(ma_top)
    hinh, truc = plt.subplots(figsize=(9, 5.5))
    for mat_na, ten, mau, dau in ((~thuoc_top, "Nhóm còn lại", "#999999", "o"),
                                  (thuoc_top, f"Thuộc {len(top)} khung dẫn đầu", MAU[0], "D")):
        truc.scatter(series.loc[mat_na, "so_phieu"], series.loc[mat_na, "diem_imdb"],
                     s=18, alpha=0.6, color=mau, marker=dau, label=ten)
    truc.set_xscale("log")
    truc.set_xlabel("Số phiếu IMDb (phiếu, thang log)")
    truc.set_ylabel("Điểm IMDb (thang 10)")
    truc.set_title("Điểm và số phiếu của từng series")
    truc.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return hinh


def ve_bieu_do(df: pd.DataFrame, thu_muc_ra, cau_hinh: CauHinh | None = None) -> list[Path]:
    """Ve 5 bieu do phuc vu cau hoi phan tich.

    Tham so:
        df: bang da lam sach.
        thu_muc_ra: thu muc ghi cac tep png.
        cau_hinh: CauHinh; neu None thi doc cau_hinh.yaml mac dinh.

    Tra ve:
        Danh sach duong dan 5 tep png.

    Ngoai le:
        LoiDuLieu: khi bang rong hoac khong khung nao du so series.
        ThieuCotError: khi bang thieu cot can thiet.
    """
    cau_hinh = cau_hinh or CauHinh.mac_dinh()
    _kiem_tra_du_lieu(df, cau_hinh)
    series, khung, tham_so, _ = _chuan_bi(df, cau_hinh)
    bang = _bang_khung(series, khung, tham_so)
    bang = bang[bang["chi_so"] == "diem_imdb"]
    toi_thieu = tham_so["so_show_toi_thieu"]
    if bang.empty:
        raise LoiDuLieu(f"Khong ve duoc bieu do: khong khung nao co tu {toi_thieu} series")
    top = bang.sort_values(["vuot_troi_dieu_chinh", "so_series"], ascending=False).head(
        cau_hinh.so_khung_hien_thi)
    top = top.assign(ten=[_ten_khung(t, g) for t, g in zip(top["thu"], top["nhom_gio"])])

    thu_muc_ra = Path(thu_muc_ra)
    thu_muc_ra.mkdir(parents=True, exist_ok=True)
    cac_hinh = (
        ("h1_nhiet_khung_gio.png", lambda: _ve_nhiet(bang, khung, toi_thieu)),
        ("h2_tho_va_dieu_chinh.png", lambda: _ve_tho_va_dieu_chinh(top)),
        ("h3_co_cau_mang.png", lambda: _ve_co_cau_mang(top, khung)),
        ("h4_diem_theo_gio.png", lambda: _ve_diem_theo_gio(khung, toi_thieu)),
        ("h5_diem_va_so_phieu.png", lambda: _ve_diem_va_so_phieu(series, khung, top)),
    )
    return [_luu(ve(), thu_muc_ra, ten, cau_hinh.dpi) for ten, ve in cac_hinh]


def ve_khao_sat(df: pd.DataFrame, thu_muc_ra, cau_hinh: CauHinh | None = None) -> Path:
    """Ve bieu do phan tan khao sat: gio phat, the loai chinh va diem IMDb.

    The loai chinh la the loai dau tien cua TVmaze, thieu thi lay cua IMDb.

    Tham so:
        df: bang da lam sach.
        thu_muc_ra: thu muc ghi tep png.
        cau_hinh: CauHinh; neu None thi doc cau_hinh.yaml mac dinh.

    Tra ve:
        Duong dan tep png.

    Ngoai le:
        LoiDuLieu: khi bang rong hoac khong con series nao sau khi loc.
        ThieuCotError: khi bang thieu cot can thiet.
    """
    cau_hinh = cau_hinh or CauHinh.mac_dinh()
    _kiem_tra_du_lieu(df, cau_hinh)
    series = _chuan_bi(df, cau_hinh)[0]
    the_loai = pd.Series(
        [(_thanh_danh_sach(a) or _thanh_danh_sach(b) or ["Unknown"])[0]
         for a, b in zip(series["the_loai_tvmaze"], series["the_loai_imdb"])], index=series.index)
    pho_bien = the_loai.value_counts().index[:SO_THE_LOAI_HIEN_THI]
    the_loai = the_loai.where(the_loai.isin(pho_bien), "Khác")
    gio = series["gio_phat"].map(
        lambda x: int(str(x).split(":")[0]) + int(str(x).split(":")[1]) / 60)
    # Xe dich nhe theo truc x de cac diem cung gio bot de len nhau
    xe_dich = np.random.default_rng(cau_hinh.seed).uniform(-0.3, 0.3, len(series))

    hinh, truc = plt.subplots(figsize=(11, 6))
    ten_nhom = list(pho_bien) + (["Khác"] if (the_loai == "Khác").any() else [])
    for i, ten in enumerate(ten_nhom):
        mat_na = the_loai == ten
        truc.scatter(gio[mat_na] + xe_dich[mat_na.to_numpy()], series.loc[mat_na, "diem_imdb"],
                     s=16, alpha=0.65, color=MAU[i % len(MAU)], label=ten)
    truc.set_xlabel("Giờ phát sóng (giờ trong ngày)")
    truc.set_ylabel("Điểm IMDb (thang 10)")
    truc.set_title("Khảo sát: điểm IMDb theo giờ phát và thể loại chính")
    truc.legend(title="Thể loại chính", loc="upper left", bbox_to_anchor=(1.01, 1))

    thu_muc_ra = Path(thu_muc_ra)
    thu_muc_ra.mkdir(parents=True, exist_ok=True)
    return _luu(hinh, thu_muc_ra, "khao_sat_gio_the_loai.png", cau_hinh.dpi)
