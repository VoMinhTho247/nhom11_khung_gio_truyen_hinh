"""Phan tich khung ngay-gio phat song: tinh muc vuot troi cua diem so."""

import json

import numpy as np
import pandas as pd

from .cau_hinh import CauHinh
from .lop_co_so import ThieuCotError

THU_TRONG_TUAN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
CHI_SO = ("diem_imdb", "log_so_phieu")
COT_CAN_CHO_LOC = ("quoc_gia_mang", "loai_show", "ngay_cong_chieu", "diem_imdb", "so_phieu",
                   "gio_phat", "cac_ngay_phat", "loai_mang", "ma_tvmaze")
THE_LOAI_KHONG_RO = "Unknown"


class ChiSoVuotTroi:
    """Tinh muc vuot troi tho, vuot troi dieu chinh va ty le con lai."""

    def __init__(self, cot_doi_chieu: list[str], nguong_nhom_nho: int = 5) -> None:
        """Khoi tao bo tinh chi so.

        Mo ta: Luu cac cot dung de lap nhom doi chieu va nguong nhom nho.
        Tham so:
            cot_doi_chieu: danh sach cot lap nhom, vd ["the_loai_chinh", "loai_mang"].
            nguong_nhom_nho: nhom co it phim hon nguong nay thi dung moc chung.
        Tra ve: None.
        Ngoai le: khong co.
        """
        self.cot_doi_chieu = cot_doi_chieu
        self.nguong_nhom_nho = nguong_nhom_nho

    @staticmethod
    def trung_vi(mang: pd.Series) -> float:
        """Tinh trung vi bang NumPy, bo qua gia tri thieu.

        Mo ta: Bo NaN roi tinh trung vi cua day gia tri.
        Tham so:
            mang: Series chua cac gia tri so.
        Tra ve: trung vi (float), hoac NaN neu khong con gia tri nao.
        Ngoai le: khong co.
        """
        sach = mang.dropna().to_numpy()
        return float(np.median(sach)) if len(sach) > 0 else float("nan")

    def tinh_phan_du_dieu_chinh(self, df: pd.DataFrame, cot_gia_tri: str) -> pd.Series:
        """Tinh chenh lech cua tung phim so voi trung vi nhom doi chieu cua no.

        Mo ta: Voi moi phim, lay diem cua phim tru di trung vi cua nhom
            (cung the loai, cung loai mang). Nhom qua nho thi dung moc chung.
        Tham so:
            df: bang du lieu da loc.
            cot_gia_tri: ten cot can tinh, vd "diem_imdb".
        Tra ve: Series cung chi muc voi df, la phan du cua tung dong.
        Ngoai le: KeyError neu thieu cot (se doi sang ThieuCotError sau).
        """
        moc_chung = self.trung_vi(df[cot_gia_tri])
        nhom = df.groupby(self.cot_doi_chieu)[cot_gia_tri]
        trung_vi_nhom = nhom.transform(self.trung_vi)
        so_phim_nhom = nhom.transform("count")

        # Nhom qua it phim thi nhieu, dung moc chung thay the
        chuan_ap_dung = np.where(
            so_phim_nhom >= self.nguong_nhom_nho, trung_vi_nhom, moc_chung
        )
        return df[cot_gia_tri] - chuan_ap_dung


# ---------------------------------------------------------------- ham tien ich
def _kiem_tra_cot(df: pd.DataFrame, cac_cot) -> None:
    """Bao ThieuCotError neu bang thieu cot nao trong cac_cot."""
    thieu = [cot for cot in cac_cot if cot not in df.columns]
    if thieu:
        raise ThieuCotError(f"Bang thieu cot bat buoc: {', '.join(thieu)}")


def _thanh_danh_sach(gia_tri: object) -> list[str]:
    """Doi gia tri o (list, mang, chuoi json hoac chuoi 'a,b') thanh danh sach chuoi."""
    if isinstance(gia_tri, str):
        try:
            gia_tri = json.loads(gia_tri)
        except ValueError:
            gia_tri = gia_tri.split(",")
    if isinstance(gia_tri, (list, tuple, np.ndarray)):
        return [str(x).strip() for x in gia_tri if str(x).strip() not in ("", "\\N", "nan")]
    return []


def trung_vi_co_trong_so(gia_tri, trong_so) -> float:
    """Tinh trung vi co trong so.

    Tham so:
        gia_tri: day gia tri so.
        trong_so: day trong so duong, cung do dai.

    Tra ve:
        Trung vi co trong so; neu tong trong so dung bang mot nua tai mot gia tri thi lay
        trung binh gia tri do voi gia tri ke tiep. NaN neu khong co gia tri.

    Ngoai le:
        ValueError: khi hai day khac do dai.
    """
    gia_tri = np.asarray(gia_tri, dtype=float)
    trong_so = np.asarray(trong_so, dtype=float)
    if len(gia_tri) != len(trong_so):
        raise ValueError("gia_tri va trong_so phai cung do dai")
    giu = ~np.isnan(gia_tri) & (trong_so > 0)
    if not giu.any():
        return float("nan")
    gia_tri, trong_so = gia_tri[giu], trong_so[giu]
    thu_tu = np.argsort(gia_tri, kind="stable")
    gia_tri, tich_luy = gia_tri[thu_tu], np.cumsum(trong_so[thu_tu])
    nua = tich_luy[-1] / 2
    vi_tri = int(np.argmax(tich_luy >= nua - 1e-12))
    if np.isclose(tich_luy[vi_tri], nua) and vi_tri + 1 < len(gia_tri):
        return float((gia_tri[vi_tri] + gia_tri[vi_tri + 1]) / 2)
    return float(gia_tri[vi_tri])


def loc_pham_vi(df: pd.DataFrame, cau_hinh: CauHinh | None = None) -> tuple[pd.DataFrame, dict]:
    """Loc cac series thuoc pham vi phan tich theo cau_hinh.yaml.

    Tham so:
        df: bang da lam sach.
        cau_hinh: CauHinh; neu None thi doc cau_hinh.yaml mac dinh.

    Tra ve:
        (bang da loc, tu dien so dong con lai sau tung buoc loc).

    Ngoai le:
        ThieuCotError: khi bang thieu cot can cho viec loc.
    """
    cau_hinh = cau_hinh or CauHinh.mac_dinh()
    tham_so = cau_hinh.cau_hinh_phan_tich
    _kiem_tra_cot(df, COT_CAN_CHO_LOC)
    nam = pd.to_datetime(df["ngay_cong_chieu"], errors="coerce").dt.year
    co_lich = df["gio_phat"].notna() & df["cac_ngay_phat"].map(
        lambda x: len(_thanh_danh_sach(x)) > 0)
    cac_buoc = [
        ("mang_dung_quoc_gia", df["quoc_gia_mang"].eq(tham_so["quoc_gia_mang"])),
        ("dung_loai_show", df["loai_show"].eq(tham_so["loai_show"])),
        ("trong_pham_vi_nam", nam.between(*tham_so["pham_vi_nam"])),
        ("co_diem_imdb", df["diem_imdb"].notna()),
        ("du_so_phieu", df["so_phieu"] >= tham_so["nguong_so_phieu"]),
        ("co_lich_phat", co_lich),
        ("co_loai_mang", df["loai_mang"].notna()),
    ]
    mat_na = pd.Series(True, index=df.index)
    nhat_ky = {"ban_dau": int(len(df))}
    for ten, dieu_kien in cac_buoc:
        mat_na &= dieu_kien.fillna(False).astype(bool)
        nhat_ky[ten] = int(mat_na.sum())
    return df[mat_na].copy(), nhat_ky
