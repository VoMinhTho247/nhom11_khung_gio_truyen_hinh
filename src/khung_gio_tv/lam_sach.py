"""Cac buoc lam sach du lieu: lop truu tuong BuocLamSach va cac lop con (moi lop mot khuyet tat).

Thu tu ap dung do BoLamSach quyet dinh, cac buoc va tham so doc tu muc `lam_sach` trong
cau_hinh.yaml. Moi buoc tu dem duoc so o/dong "con van de" (dem_van_de) de thong_ke_lam_sach
so sanh bang truoc va bang sau.
"""
import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .cau_hinh import CauHinh
from .lop_co_so import LoiCauHinh, ThieuCotError

KHOA_THONG_KE = ("gia_tri_thieu", "ban_ghi_trung", "kieu_sai", "danh_muc_chuan_hoa")
CACH_CHUAN_HOA_CHU = ("giu_nguyen", "viet_hoa", "viet_thuong", "viet_hoa_dau_tu")
CACH_XU_LY_THIEU = ("loai_bo", "gia_tri_mac_dinh", "tu_dien_thay_the")
NHAT_KY = logging.getLogger("chay.lam_sach")


# ---------------------------------------------------------------- ham dung chung (noi bo)
def _kiem_tra_cot(df: pd.DataFrame, cac_cot: list[str], noi: str) -> None:
    """Bao ThieuCotError neu bang thieu cot; thong bao ghi ro buoc gap loi va moi cot thieu."""
    cot_thieu = [cot for cot in cac_cot if cot not in df.columns]
    if cot_thieu:
        raise ThieuCotError(f"{noi}: bang thieu cot bat buoc {cot_thieu}")


def _la_thieu_ngam(gia_tri: object, gia_tri_ngam: tuple[str, ...]) -> bool:
    """True neu o la thieu ngam: chuoi nam trong gia_tri_ngam (sau khi cat khoang trang)
    hoac danh sach rong."""
    if isinstance(gia_tri, str):
        return gia_tri.strip() in gia_tri_ngam
    return isinstance(gia_tri, (list, tuple)) and len(gia_tri) == 0


def _mat_na_thieu(cot: pd.Series, gia_tri_ngam: tuple[str, ...]) -> pd.Series:
    """Mat na True o moi o thieu: NaN that hoac thieu ngam (chuoi rong, `\\N`, danh sach rong)."""
    return cot.isna() | cot.map(lambda x: _la_thieu_ngam(x, gia_tri_ngam)).astype(bool)


def _la_so(gia_tri: object) -> bool:
    """True neu gia_tri la so (int/float, khong tinh bool)."""
    return isinstance(gia_tri, (int, float, np.integer, np.floating)) and not isinstance(
        gia_tri, (bool, np.bool_))


def _khac_nhau(truoc: object, sau: object) -> bool:
    """So sanh hai o, coi hai o thieu la bang nhau va so sanh duoc ca danh sach."""
    if isinstance(truoc, list) or isinstance(sau, list):
        return truoc != sau
    if pd.isna(truoc) and pd.isna(sau):
        return False
    return bool(truoc != sau)

# ---------------------------------------------------------------- lop truu tuong
class BuocLamSach(ABC):
    """Mot buoc lam sach: nhan mot bang, tra ve bang moi, va tu dem so van de con trong bang."""

    KHOA_THONG_KE: str = ""   # khoa trong thong_ke_lam_sach ma buoc nay dong gop

    @abstractmethod
    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ap dung buoc lam sach len mot bang.

        Tham so:
            df: bang du lieu dau vao; khong bi sua truc tiep.

        Tra ve:
            Bang moi da qua buoc lam sach.

        Ngoai le:
            ThieuCotError: khi bang thieu mot hay nhieu cot ma buoc nay can.
        """

    @abstractmethod
    def dem_van_de(self, df: pd.DataFrame) -> int:
        """Dem so o (hoac so dong) trong bang ma buoc nay se xu ly.

        Tham so:
            df: bang can dem; khong bi sua.

        Tra ve:
            So nguyen khong am. Bang da sach thi tra ve 0.

        Ngoai le:
            ThieuCotError: khi bang thieu mot hay nhieu cot ma buoc nay can.
        """

    @abstractmethod
    def dong_van_de(self, df: pd.DataFrame) -> list:
        """Liet ke nhan chi muc (index) cac dong ma buoc nay se xu ly.

        Tham so:
            df: bang can kiem tra; khong bi sua.

        Tra ve:
            Danh sach nhan chi muc cua cac dong co van de (rong neu bang da sach).

        Ngoai le:
            ThieuCotError: khi bang thieu mot hay nhieu cot ma buoc nay can.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

# ---------------------------------------------------------------- buoc 1: ep kieu
class BuocEpKieu(BuocLamSach):
    """Ep kieu cac cot: so nguyen, so thuc, ngay, gio HH:MM. O khong ep duoc thanh thieu (NaN)."""

    KHOA_THONG_KE = "kieu_sai"
    MAU_GIO = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")   # HH:MM, 00:00 den 23:59

    def __init__(self, cot_so_nguyen: list[str] | None = None,
                 cot_so_thuc: list[str] | None = None, cot_ngay: list[str] | None = None,
                 cot_gio: list[str] | None = None, gia_tri_ngam: tuple[str, ...] = (),
                 dinh_dang_ngay: str = "%Y-%m-%d") -> None:
        """Khoi tao buoc ep kieu.

        Tham so:
            cot_so_nguyen: cac cot ep sang so nguyen (kieu Int64, cho phep thieu).
            cot_so_thuc: cac cot ep sang so thuc (float64).
            cot_ngay: cac cot ep sang ngay (datetime64).
            cot_gio: cac cot gio, chi giu gia tri dung dinh dang HH:MM.
            gia_tri_ngam: cac chuoi duoc coi la thieu (vi du "\\N", "").
            dinh_dang_ngay: dinh dang ngay theo strptime.

        Ngoai le:
            LoiCauHinh: khi khong co cot nao de ep kieu.
        """
        if not (cot_so_nguyen or cot_so_thuc or cot_ngay or cot_gio):
            raise LoiCauHinh("BuocEpKieu: phai cung cap it nhat mot danh sach cot de ep kieu")
        self._cot_so_nguyen = list(cot_so_nguyen or [])
        self._cot_so_thuc = list(cot_so_thuc or [])
        self._cot_ngay = list(cot_ngay or [])
        self._cot_gio = list(cot_gio or [])
        self._gia_tri_ngam = tuple(gia_tri_ngam)
        self._dinh_dang_ngay = dinh_dang_ngay
        self._so_o_khong_hop_le: dict[str, int] = {}

    @property
    def tat_ca_cot(self) -> list[str]:
        """Tra ve danh sach moi cot ma buoc nay ep kieu."""
        return self._cot_so_nguyen + self._cot_so_thuc + self._cot_ngay + self._cot_gio

    @property
    def so_o_khong_hop_le(self) -> dict[str, int]:
        """Tra ve so o co gia tri nhung khong ep duoc (thanh thieu) o lan ap_dung gan nhat."""
        return dict(self._so_o_khong_hop_le)

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ep kieu cac cot theo danh sach da khai bao.

        Tham so:
            df: bang du lieu dau vao; khong bi sua truc tiep.

        Tra ve:
            Bang moi da ep kieu; o khong ep duoc thanh thieu va duoc dem vao so_o_khong_hop_le.

        Ngoai le:
            ThieuCotError: khi mot cot can ep khong co trong df.
        """
        _kiem_tra_cot(df, self.tat_ca_cot, "BuocEpKieu")
        ket_qua = df.copy()
        self._so_o_khong_hop_le = {}
        for cot in self.tat_ca_cot:
            sach = ket_qua[cot].mask(_mat_na_thieu(ket_qua[cot], self._gia_tri_ngam))
            if cot in self._cot_so_nguyen or cot in self._cot_so_thuc:
                moi = pd.to_numeric(sach, errors="coerce")
                if cot in self._cot_so_nguyen:
                    moi = moi.mask(moi.notna() & (moi % 1 != 0))   # 8.5 khong phai so nguyen
                    moi = moi.astype("Int64")
                else:
                    moi = moi.astype("float64")
            elif cot in self._cot_ngay:
                moi = pd.to_datetime(sach, format=self._dinh_dang_ngay, errors="coerce")
            else:
                chuoi = sach.astype("string").str.strip()
                hop_le = chuoi.str.match(self.MAU_GIO.pattern).fillna(False).astype(bool)
                moi = chuoi.where(hop_le, pd.NA)
            self._so_o_khong_hop_le[cot] = int((moi.isna() & sach.notna()).sum())
            ket_qua[cot] = moi
        return ket_qua

    def dem_van_de(self, df: pd.DataFrame) -> int:
        """Dem so o co gia tri nhung sai kieu: chuoi thay vi so/ngay, so le o cot nguyen,
        gio khong dung HH:MM. O thieu khong tinh.

        Tham so:
            df: bang can dem; khong bi sua.

        Tra ve:
            Tong so o sai kieu o moi cot ep kieu.

        Ngoai le:
            ThieuCotError: khi mot cot can ep khong co trong df.
        """
        return int(self._mat_na_sai_kieu(df).to_numpy().sum())

    def dong_van_de(self, df: pd.DataFrame) -> list:
        """Liet ke nhan chi muc cac dong co it nhat mot o sai kieu.

        Tham so:
            df: bang can kiem tra; khong bi sua.

        Tra ve:
            Danh sach nhan chi muc cac dong co o sai kieu.

        Ngoai le:
            ThieuCotError: khi mot cot can ep khong co trong df.
        """
        return df.index[self._mat_na_sai_kieu(df).any(axis=1).to_numpy()].tolist()

    def _mat_na_sai_kieu(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bang True/False cung hinh dang cac cot ep kieu: True o o co gia tri nhung sai kieu."""
        _kiem_tra_cot(df, self.tat_ca_cot, "BuocEpKieu")
        kiem_tra = {}
        kiem_tra.update({c: lambda x: _la_so(x) and float(x).is_integer()
                         for c in self._cot_so_nguyen})
        kiem_tra.update({c: _la_so for c in self._cot_so_thuc})
        kiem_tra.update({c: lambda x: isinstance(x, datetime) for c in self._cot_ngay})
        kiem_tra.update({c: lambda x: isinstance(x, str) and bool(self.MAU_GIO.match(x.strip()))
                         for c in self._cot_gio})
        mat_na = pd.DataFrame(False, index=df.index, columns=list(kiem_tra))
        for cot, dung_kieu in kiem_tra.items():
            co_gia_tri = ~_mat_na_thieu(df[cot], self._gia_tri_ngam)
            sai = ~df[cot].map(dung_kieu).astype(bool)
            mat_na[cot] = (co_gia_tri & sai).to_numpy()
        return mat_na

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(cot_so_nguyen={self._cot_so_nguyen!r}, "
                f"cot_so_thuc={self._cot_so_thuc!r}, cot_ngay={self._cot_ngay!r}, "
                f"cot_gio={self._cot_gio!r})")

