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


class BoLocPhamVi:
    """Loc cac series thuoc pham vi phan tich theo cau_hinh.yaml."""

    def __init__(self, cau_hinh: CauHinh | None = None) -> None:
        """Doc tham so loc; neu cau_hinh la None thi doc cau_hinh.yaml mac dinh."""
        self.tham_so = (cau_hinh or CauHinh.mac_dinh()).cau_hinh_phan_tich

    def loc(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Loc bang theo tung dieu kien pham vi.

        Tham so:
            df: bang da lam sach.

        Tra ve:
            (bang da loc, tu dien so dong con lai sau tung buoc loc).

        Ngoai le:
            ThieuCotError: khi bang thieu cot can cho viec loc.
        """
        tham_so = self.tham_so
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
    return BoLocPhamVi(cau_hinh).loc(df)


def _tach_the_loai(df: pd.DataFrame) -> pd.DataFrame:
    """Moi (series, the loai) mot dong, trong so 1/k. TVmaze uu tien, IMDb du phong."""
    dong = []
    for ma, tvmaze, imdb in zip(df["ma_tvmaze"], df["the_loai_tvmaze"], df["the_loai_imdb"]):
        cac = _thanh_danh_sach(tvmaze) or _thanh_danh_sach(imdb) or [THE_LOAI_KHONG_RO]
        cac = sorted(set(cac))
        dong.extend((ma, the_loai, 1.0 / len(cac)) for the_loai in cac)
    return pd.DataFrame(dong, columns=["ma_tvmaze", "the_loai", "trong_so"])


def _them_chi_so(df: pd.DataFrame) -> pd.DataFrame:
    """Them cot log_so_phieu (log tu nhien cua so phieu)."""
    ket_qua = df.copy()
    ket_qua["log_so_phieu"] = np.log(ket_qua["so_phieu"].astype(float))
    return ket_qua


def tinh_phan_du_theo_the_loai(series: pd.DataFrame, cot_gia_tri: str,
                               nguong_nhom_nho: int) -> pd.Series:
    """Phan du cua tung series so voi trung vi nhom (the loai x loai mang), co trong so.

    Tham so:
        series: moi dong mot series (ma_tvmaze duy nhat), co cot the loai va loai_mang.
        cot_gia_tri: cot can tinh.
        nguong_nhom_nho: nhom it series hon nguong thi lui ve loai mang, roi moc chung.

    Tra ve:
        Series phan du, chi muc theo ma_tvmaze.

    Ngoai le:
        ThieuCotError: khi thieu cot can thiet.
    """
    _kiem_tra_cot(series, ["ma_tvmaze", "loai_mang", cot_gia_tri])
    gia_tri = series.set_index("ma_tvmaze")[cot_gia_tri]
    loai_mang = series.set_index("ma_tvmaze")["loai_mang"]
    moc_chung = ChiSoVuotTroi.trung_vi(gia_tri)
    trung_vi_mang = gia_tri.groupby(loai_mang).median()
    theo_the_loai = _tach_the_loai(series)
    theo_the_loai["gia_tri"] = theo_the_loai["ma_tvmaze"].map(gia_tri)
    theo_the_loai["loai_mang"] = theo_the_loai["ma_tvmaze"].map(loai_mang)
    chuan = {}
    for khoa, nhom in theo_the_loai.groupby(["the_loai", "loai_mang"]):
        if nhom["ma_tvmaze"].nunique() >= nguong_nhom_nho:
            chuan[khoa] = trung_vi_co_trong_so(nhom["gia_tri"], nhom["trong_so"])
        else:
            chuan[khoa] = trung_vi_mang.get(khoa[1], moc_chung)
    theo_the_loai["chuan"] = [chuan[(t, m)] for t, m in
                              zip(theo_the_loai["the_loai"], theo_the_loai["loai_mang"])]
    theo_the_loai["chuan_nhan_trong_so"] = theo_the_loai["chuan"] * theo_the_loai["trong_so"]
    chuan_series = theo_the_loai.groupby("ma_tvmaze")["chuan_nhan_trong_so"].sum()
    return gia_tri - chuan_series.reindex(gia_tri.index)


def _them_khung_gio(df: pd.DataFrame, do_rong: int) -> pd.DataFrame:
    """Moi (series, thu, nhom_gio) mot dong; mot series chi tinh mot lan o moi khung."""
    gio = df["gio_phat"].map(lambda x: int(str(x).split(":")[0]))
    khung = df.assign(nhom_gio=(gio // do_rong) * do_rong,
                      thu=df["cac_ngay_phat"].map(_thanh_danh_sach))
    khung = khung.explode("thu").dropna(subset=["thu"])
    return khung.drop_duplicates(["ma_tvmaze", "thu", "nhom_gio"]).reset_index(drop=True)


def _bang_khung(series: pd.DataFrame, khung: pd.DataFrame, tham_so: dict) -> pd.DataFrame:
    """Bang vuot troi tho / dieu chinh / ty le con lai cho tung khung va tung chi so."""
    dong = []
    for chi_so in CHI_SO:
        moc_chung = ChiSoVuotTroi.trung_vi(series[chi_so])
        phan_du = tinh_phan_du_theo_the_loai(series, chi_so, tham_so["nguong_nhom_nho"])
        khung_chi_so = khung.assign(phan_du=khung["ma_tvmaze"].map(phan_du))
        for (thu, gio), nhom in khung_chi_so.groupby(["thu", "nhom_gio"]):
            if len(nhom) < tham_so["so_show_toi_thieu"]:
                continue
            tho = ChiSoVuotTroi.trung_vi(nhom[chi_so]) - moc_chung
            dieu_chinh = ChiSoVuotTroi.trung_vi(nhom["phan_du"])
            dong.append({"thu": thu, "nhom_gio": int(gio), "chi_so": chi_so,
                         "so_series": int(len(nhom)), "moc_chung": moc_chung,
                         "vuot_troi_tho": tho, "vuot_troi_dieu_chinh": dieu_chinh,
                         "ty_le_con_lai_pct": dieu_chinh / tho * 100 if tho > 0 else np.nan})
    cot = ["thu", "nhom_gio", "chi_so", "so_series", "moc_chung", "vuot_troi_tho",
           "vuot_troi_dieu_chinh", "ty_le_con_lai_pct"]
    bang = pd.DataFrame(dong, columns=cot)
    bang["_thu"] = bang["thu"].map(THU_TRONG_TUAN.index)
    return bang.sort_values(["chi_so", "_thu", "nhom_gio"]).drop(columns="_thu").reset_index(
        drop=True)


def _chuan_bi(df: pd.DataFrame, cau_hinh: CauHinh | None):
    """Loc, them chi so va khung gio. Tra ve (series, khung, tham_so, nhat_ky_loc)."""
    cau_hinh = cau_hinh or CauHinh.mac_dinh()
    tham_so = cau_hinh.cau_hinh_phan_tich
    da_loc, nhat_ky = loc_pham_vi(df, cau_hinh)
    da_loc = _them_chi_so(da_loc.drop_duplicates("ma_tvmaze"))
    for cot in ("the_loai_tvmaze", "the_loai_imdb"):
        if cot not in da_loc.columns:
            da_loc[cot] = None
    khung = _them_khung_gio(da_loc, tham_so["do_rong_nhom_gio"])
    return da_loc, khung, tham_so, nhat_ky


# ---------------------------------------------------------------- ham cong khai
def tong_hop(df: pd.DataFrame, theo: list[str]) -> pd.DataFrame:
    """Tong hop so lieu theo cac cot duoc chi dinh.

    Tham so:
        df: bang du lieu da lam sach.
        theo: danh sach ten cot dung de nhom.

    Tra ve:
        Bang moi, moi dong la mot nhom, kem so series, trung vi, Q1, Q3 cua diem IMDb va
        trung vi so phieu.

    Ngoai le:
        ThieuCotError: khi mot ten cot trong `theo` hoac cot diem_imdb, so_phieu khong co.
    """
    _kiem_tra_cot(df, [*theo, "diem_imdb", "so_phieu"])
    cot = [*theo, "so_series", "diem_trung_vi", "diem_q1", "diem_q3", "so_phieu_trung_vi"]
    if df.empty:
        return pd.DataFrame(columns=cot)
    df = df.assign(diem_imdb=pd.to_numeric(df["diem_imdb"], errors="coerce"),
                   so_phieu=pd.to_numeric(df["so_phieu"], errors="coerce"))
    nhom = df.groupby(theo, dropna=False)
    ket_qua = pd.DataFrame({
        "so_series": nhom.size(),
        "diem_trung_vi": nhom["diem_imdb"].median(),
        "diem_q1": nhom["diem_imdb"].quantile(0.25),
        "diem_q3": nhom["diem_imdb"].quantile(0.75),
        "so_phieu_trung_vi": nhom["so_phieu"].median(),
    })
    return ket_qua.reset_index()[cot]


def tao_cac_bang(df: pd.DataFrame, cau_hinh: CauHinh | None = None) -> dict[str, pd.DataFrame]:
    """Tao cac bang ket qua de chay.py ghi vao ket_qua/bang.

    Tham so:
        df: bang da lam sach.
        cau_hinh: CauHinh; neu None thi doc cau_hinh.yaml mac dinh.

    Tra ve:
        Tu dien ten bang -> DataFrame: thong_ke_theo_khung, thong_ke_theo_loai_mang,
        thong_ke_theo_the_loai, vuot_troi_theo_khung, loc_pham_vi.

    Ngoai le:
        ThieuCotError: khi bang thieu cot can thiet.
    """
    series, khung, tham_so, nhat_ky = _chuan_bi(df, cau_hinh)
    the_loai = _tach_the_loai(series).merge(
        series[["ma_tvmaze", "diem_imdb", "so_phieu"]], on="ma_tvmaze")
    return {
        "thong_ke_theo_khung": tong_hop(khung, ["thu", "nhom_gio"]),
        "thong_ke_theo_loai_mang": tong_hop(series, ["loai_mang"]),
        "thong_ke_theo_the_loai": tong_hop(the_loai, ["the_loai"]),
        "vuot_troi_theo_khung": _bang_khung(series, khung, tham_so),
        "loc_pham_vi": pd.DataFrame({"buoc": list(nhat_ky), "so_dong": list(nhat_ky.values())}),
    }


def tra_loi_cau_hoi(df: pd.DataFrame, cau_hinh: CauHinh | None = None) -> dict:
    """Tra loi cau hoi: khung ngay-gio nao co series scripted an khach nhat.

    Tham so:
        df: bang da lam sach.
        cau_hinh: CauHinh; neu None thi doc cau_hinh.yaml mac dinh.

    Tra ve:
        Tu dien: so_series_phan_tich, so_khung_du_dieu_kien, moc_chung_diem, khung_diem_tot_nhat,
        khung_so_phieu_tot_nhat (moi khung la dict thu, nhom_gio, vuot_troi_dieu_chinh, so_series;
        None neu khong co khung nao du so series).

    Ngoai le:
        ThieuCotError: khi bang thieu cot can thiet.
    """
    series, khung, tham_so, _ = _chuan_bi(df, cau_hinh)
    bang = _bang_khung(series, khung, tham_so)

    def tot_nhat(chi_so: str) -> dict | None:
        phan = bang[bang["chi_so"] == chi_so]
        if phan.empty:
            return None
        dong = phan.sort_values(["vuot_troi_dieu_chinh", "so_series"], ascending=False).iloc[0]
        return {"thu": str(dong["thu"]), "nhom_gio": int(dong["nhom_gio"]),
                "vuot_troi_dieu_chinh": round(float(dong["vuot_troi_dieu_chinh"]), 4),
                "so_series": int(dong["so_series"])}

    return {
        "so_series_phan_tich": int(len(series)),
        "so_khung_du_dieu_kien": int(len(bang[bang["chi_so"] == CHI_SO[0]])),
        "moc_chung_diem": round(ChiSoVuotTroi.trung_vi(series["diem_imdb"]), 4)
        if len(series) else None,
        "khung_diem_tot_nhat": tot_nhat("diem_imdb"),
        "khung_so_phieu_tot_nhat": tot_nhat("log_so_phieu"),
    }
