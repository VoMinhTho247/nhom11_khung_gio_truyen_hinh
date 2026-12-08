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

# ---------------------------------------------------------------- buoc 2: chuan hoa danh muc
class BuocChuanHoaDanhMuc(BuocLamSach):
    """Chuan hoa cot danh muc: cat khoang trang, dong nhat chu hoa/thuong, doi theo tu dien,
    gop cac cach viet khac nhau cua cung mot gia tri. Cot dang danh sach duoc xu ly tung phan tu."""

    KHOA_THONG_KE = "danh_muc_chuan_hoa"

    def __init__(self, cot_danh_muc: list[str], xoa_khoang_trang: bool = True,
                 chuan_hoa_chu: str = "giu_nguyen",
                 tu_dien_thay_the: dict[str, dict[str, str]] | None = None,
                 gop_bien_the: bool = False) -> None:
        """Khoi tao buoc chuan hoa danh muc.

        Tham so:
            cot_danh_muc: cac cot danh muc can chuan hoa.
            xoa_khoang_trang: cat khoang trang dau/cuoi va gop khoang trang lien tiep.
            chuan_hoa_chu: mot trong giu_nguyen, viet_hoa, viet_thuong, viet_hoa_dau_tu
                (luu y viet_hoa_dau_tu doi "HBO" thanh "Hbo").
            tu_dien_thay_the: cot -> {gia_tri cu -> gia_tri moi}; gia tri cu viet theo dang
                da qua cac buoc cat khoang trang va doi chu o tren.
            gop_bien_the: gop cac cach viet chi khac nhau o hoa/thuong, dau cach, dau cau
                (vi du "E!" va "E") ve cach viet xuat hien nhieu nhat.

        Ngoai le:
            LoiCauHinh: khi cot_danh_muc rong hoac chuan_hoa_chu khong hop le.
        """
        if not cot_danh_muc:
            raise LoiCauHinh("BuocChuanHoaDanhMuc: cot_danh_muc khong duoc rong")
        if chuan_hoa_chu not in CACH_CHUAN_HOA_CHU:
            raise LoiCauHinh(f"BuocChuanHoaDanhMuc: chuan_hoa_chu phai la mot trong "
                             f"{CACH_CHUAN_HOA_CHU}, nhan duoc {chuan_hoa_chu!r}")
        self._cot_danh_muc = list(cot_danh_muc)
        self._xoa_khoang_trang = bool(xoa_khoang_trang)
        self._chuan_hoa_chu = chuan_hoa_chu
        self._tu_dien_thay_the = {cot: dict(bang) for cot, bang in (tu_dien_thay_the or {}).items()}
        self._gop_bien_the = bool(gop_bien_the)
        self._so_o_da_chuan_hoa: dict[str, int] = {}

    @property
    def cot_danh_muc(self) -> list[str]:
        """Tra ve ban sao danh sach cot danh muc."""
        return list(self._cot_danh_muc)

    @property
    def so_o_da_chuan_hoa(self) -> dict[str, int]:
        """Tra ve so o da duoc doi gia tri moi cot o lan ap_dung gan nhat."""
        return dict(self._so_o_da_chuan_hoa)

    def lay_tu_dien_thay_the(self, cot: str) -> dict[str, str] | None:
        """Lay tu dien thay the cua mot cot.

        Tham so:
            cot: ten cot danh muc.

        Tra ve:
            Ban sao tu dien gia tri cu -> gia tri moi, hoac None neu cot khong co tu dien.
        """
        bang = self._tu_dien_thay_the.get(cot)
        return None if bang is None else dict(bang)

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Chuan hoa cac cot danh muc.

        Tham so:
            df: bang du lieu dau vao; khong bi sua truc tiep.

        Tra ve:
            Bang moi co cac cot danh muc da chuan hoa.

        Ngoai le:
            ThieuCotError: khi mot cot danh muc khong co trong df.
        """
        ket_qua, self._so_o_da_chuan_hoa, _ = self._chuan_hoa(df)
        return ket_qua

    def dem_van_de(self, df: pd.DataFrame) -> int:
        """Dem so o se bi doi gia tri neu chuan hoa (bang da chuan hoa thi bang 0).

        Tham so:
            df: bang can dem; khong bi sua.

        Tra ve:
            Tong so o khac sau khi chuan hoa o moi cot danh muc.

        Ngoai le:
            ThieuCotError: khi mot cot danh muc khong co trong df.
        """
        return sum(self._chuan_hoa(df)[1].values())

    def dong_van_de(self, df: pd.DataFrame) -> list:
        """Liet ke nhan chi muc cac dong co it nhat mot o se bi doi gia tri khi chuan hoa.

        Tham so:
            df: bang can kiem tra; khong bi sua.

        Tra ve:
            Danh sach nhan chi muc cac dong se bi doi.

        Ngoai le:
            ThieuCotError: khi mot cot danh muc khong co trong df.
        """
        return df.index[self._chuan_hoa(df)[2]].tolist()

    def _chuan_hoa(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], np.ndarray]:
        """Chuan hoa moi cot danh muc, tra ve bang moi, so o doi theo cot, mat na dong bi doi."""
        _kiem_tra_cot(df, self._cot_danh_muc + list(self._tu_dien_thay_the), "BuocChuanHoaDanhMuc")
        ket_qua = df.copy()
        so_o_doi = {}
        dong_doi = np.zeros(len(df), dtype=bool)
        for cot in dict.fromkeys(self._cot_danh_muc + list(self._tu_dien_thay_the)):
            goc = ket_qua[cot]
            moi = goc.map(lambda x, c=cot: self._chuan_hoa_gia_tri(c, x))
            if self._gop_bien_the:
                bang_chuan = self._bang_cach_viet_chuan(moi)
                moi = moi.map(lambda x: self._doi_cach_viet(x, bang_chuan))
            doi = np.array([_khac_nhau(a, b) for a, b in zip(goc, moi)], dtype=bool)
            so_o_doi[cot] = int(doi.sum())
            dong_doi |= doi
            ket_qua[cot] = moi
        return ket_qua, so_o_doi, dong_doi

    def _chuan_hoa_chuoi(self, cot: str, chuoi: str) -> str:
        """Cat khoang trang, doi chu, roi doi theo tu dien cua cot."""
        if self._xoa_khoang_trang:
            chuoi = re.sub(r"\s+", " ", chuoi).strip()
        if self._chuan_hoa_chu == "viet_thuong":
            chuoi = chuoi.lower()
        elif self._chuan_hoa_chu == "viet_hoa":
            chuoi = chuoi.upper()
        elif self._chuan_hoa_chu == "viet_hoa_dau_tu":
            chuoi = chuoi.title()
        return self._tu_dien_thay_the.get(cot, {}).get(chuoi, chuoi)

    def _chuan_hoa_gia_tri(self, cot: str, gia_tri: object) -> object:
        """Chuan hoa mot o: chuoi, hoac tung phan tu chuoi cua danh sach; o khac giu nguyen."""
        if isinstance(gia_tri, str):
            return self._chuan_hoa_chuoi(cot, gia_tri)
        if isinstance(gia_tri, list):
            return [self._chuan_hoa_chuoi(cot, x) if isinstance(x, str) else x for x in gia_tri]
        return gia_tri

    @staticmethod
    def _cac_chuoi(gia_tri: object) -> list[str]:
        """Liet ke cac chuoi trong mot o (mot chuoi, hoac cac phan tu chuoi cua danh sach)."""
        if isinstance(gia_tri, str):
            return [gia_tri]
        if isinstance(gia_tri, list):
            return [x for x in gia_tri if isinstance(x, str)]
        return []

    @staticmethod
    def _khoa_so_khop(chuoi: str) -> str:
        """Khoa so khop: bo hoa/thuong, dau cach, dau cau va gach duoi."""
        return re.sub(r"[\W_]+", "", chuoi.casefold())

    def _bang_cach_viet_chuan(self, cot: pd.Series) -> dict[str, str]:
        """Voi moi nhom cach viet cung khoa so khop, chon cach viet xuat hien nhieu nhat
        (hoa nhau thi chon theo thu tu chu cai) lam cach viet chuan."""
        dem = Counter(s for gia_tri in cot for s in self._cac_chuoi(gia_tri))
        nhom: dict[str, list[str]] = {}
        for chuoi in dem:
            khoa = self._khoa_so_khop(chuoi)
            if khoa:
                nhom.setdefault(khoa, []).append(chuoi)
        bang = {}
        for cac_cach_viet in nhom.values():
            chuan = min(cac_cach_viet, key=lambda s: (-dem[s], s))
            bang.update({s: chuan for s in cac_cach_viet})
        return bang

    def _doi_cach_viet(self, gia_tri: object, bang_chuan: dict[str, str]) -> object:
        """Doi mot o ve cach viet chuan theo bang_chuan."""
        if isinstance(gia_tri, str):
            return bang_chuan.get(gia_tri, gia_tri)
        if isinstance(gia_tri, list):
            return [bang_chuan.get(x, x) if isinstance(x, str) else x for x in gia_tri]
        return gia_tri

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(cot_danh_muc={self._cot_danh_muc!r}, "
                f"xoa_khoang_trang={self._xoa_khoang_trang!r}, "
                f"chuan_hoa_chu={self._chuan_hoa_chu!r}, gop_bien_the={self._gop_bien_the!r}, "
                f"tu_dien_thay_the={self._tu_dien_thay_the!r})")

# ---------------------------------------------------------------- buoc 3: bo trung
class BuocBoTrung(BuocLamSach):
    """Bo ban ghi trung theo cot dinh danh; dong thieu khoa duoc giu nguyen."""

    KHOA_THONG_KE = "ban_ghi_trung"
    CACH_GIU_HOP_LE = ("first", "last")

    def __init__(self, khoa_dinh_danh: list[str], giu: str = "first") -> None:
        """Khoi tao buoc bo trung.

        Tham so:
            khoa_dinh_danh: cac cot cung xac dinh mot ban ghi (vi du ["ma_tvmaze"]).
            giu: giu ban ghi dau tien ("first") hay cuoi cung ("last") trong nhom trung.

        Ngoai le:
            LoiCauHinh: khi khoa_dinh_danh rong hoac giu khong hop le.
        """
        if not khoa_dinh_danh:
            raise LoiCauHinh("BuocBoTrung: khoa_dinh_danh khong duoc rong")
        if giu not in self.CACH_GIU_HOP_LE:
            raise LoiCauHinh(f"BuocBoTrung: giu phai la 'first' hoac 'last', nhan duoc {giu!r}")
        self._khoa_dinh_danh = list(khoa_dinh_danh)
        self._giu = giu
        self._so_dong_da_bo = 0

    @property
    def khoa_dinh_danh(self) -> list[str]:
        """Tra ve ban sao danh sach cot dinh danh."""
        return list(self._khoa_dinh_danh)

    @property
    def so_dong_da_bo(self) -> int:
        """Tra ve so dong bi bo o lan ap_dung gan nhat (0 neu chua chay)."""
        return self._so_dong_da_bo

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bo ban ghi trung theo cac cot dinh danh.

        Tham so:
            df: bang du lieu dau vao; khong bi sua truc tiep.

        Tra ve:
            Bang moi da bo dong trung, danh lai chi muc tu 0.

        Ngoai le:
            ThieuCotError: khi bang thieu mot cot dinh danh.
        """
        bi_bo = self._mat_na_dong_trung(df)
        self._so_dong_da_bo = int(bi_bo.sum())
        return df[~bi_bo].reset_index(drop=True)

    def dem_van_de(self, df: pd.DataFrame) -> int:
        """Dem so dong trung se bi bo.

        Tham so:
            df: bang can dem; khong bi sua.

        Tra ve:
            So dong co khoa dinh danh trung voi mot dong giu lai.

        Ngoai le:
            ThieuCotError: khi bang thieu mot cot dinh danh.
        """
        return int(self._mat_na_dong_trung(df).sum())

    def dong_van_de(self, df: pd.DataFrame) -> list:
        """Liet ke nhan chi muc cac dong trung se bi bo (khong gom dong duoc giu lai).

        Tham so:
            df: bang can kiem tra; khong bi sua.

        Tra ve:
            Danh sach nhan chi muc cac dong trung.

        Ngoai le:
            ThieuCotError: khi bang thieu mot cot dinh danh.
        """
        return df.index[self._mat_na_dong_trung(df).to_numpy()].tolist()

    def _mat_na_dong_trung(self, df: pd.DataFrame) -> pd.Series:
        """Mat na True o dong trung khoa (dong thieu khoa khong bi coi la trung)."""
        _kiem_tra_cot(df, self._khoa_dinh_danh, "BuocBoTrung")
        co_khoa = df[self._khoa_dinh_danh].notna().all(axis=1)
        return co_khoa & df.duplicated(subset=self._khoa_dinh_danh, keep=self._giu)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(khoa_dinh_danh={self._khoa_dinh_danh!r}, giu={self._giu!r})"

# ---------------------------------------------------------------- buoc 4: xu ly thieu
class BuocXuLyThieu(BuocLamSach):
    """Xu ly o thieu o cac cot bat buoc: loai dong, dien gia tri mac dinh, hoac thay theo tu dien.

    Thieu gom NaN that va thieu ngam (chuoi rong, `\\N`, danh sach rong)."""

    KHOA_THONG_KE = "gia_tri_thieu"

    def __init__(self, cot_bat_buoc: list[str], cach_xu_ly: str = "loai_bo",
                 gia_tri_mac_dinh: dict[str, object] | None = None,
                 tu_dien_thay_the: dict[str, dict[object, object]] | None = None,
                 gia_tri_ngam: tuple[str, ...] = ()) -> None:
        """Khoi tao buoc xu ly thieu.

        Tham so:
            cot_bat_buoc: cac cot khong duoc thieu.
            cach_xu_ly: "loai_bo" (bo dong), "gia_tri_mac_dinh" hoac "tu_dien_thay_the".
            gia_tri_mac_dinh: cot -> gia tri dien vao o thieu.
            tu_dien_thay_the: cot -> {gia_tri cu -> gia_tri moi}, ap dung truoc khi tim o thieu.
            gia_tri_ngam: cac chuoi duoc coi la thieu (vi du "\\N", "").

        Ngoai le:
            LoiCauHinh: khi cot_bat_buoc rong, cach_xu_ly khong hop le, hoac thieu tham so can.
        """
        if not cot_bat_buoc:
            raise LoiCauHinh("BuocXuLyThieu: cot_bat_buoc khong duoc rong")
        if cach_xu_ly not in CACH_XU_LY_THIEU:
            raise LoiCauHinh(f"BuocXuLyThieu: cach_xu_ly phai la mot trong {CACH_XU_LY_THIEU}, "
                             f"nhan duoc {cach_xu_ly!r}")
        if cach_xu_ly == "gia_tri_mac_dinh" and not gia_tri_mac_dinh:
            raise LoiCauHinh("BuocXuLyThieu: can gia_tri_mac_dinh khi "
                             "cach_xu_ly='gia_tri_mac_dinh'")
        if cach_xu_ly == "tu_dien_thay_the" and not tu_dien_thay_the:
            raise LoiCauHinh("BuocXuLyThieu: can tu_dien_thay_the khi "
                             "cach_xu_ly='tu_dien_thay_the'")
        self._cot_bat_buoc = list(cot_bat_buoc)
        self._cach_xu_ly = cach_xu_ly
        self._gia_tri_mac_dinh = dict(gia_tri_mac_dinh or {})
        self._tu_dien_thay_the = {cot: dict(bang) for cot, bang in (tu_dien_thay_the or {}).items()}
        self._gia_tri_ngam = tuple(gia_tri_ngam)
        self._so_dong_da_bo = 0
        self._so_o_da_dien: dict[str, int] = {}

    @property
    def cot_bat_buoc(self) -> list[str]:
        """Tra ve ban sao danh sach cot bat buoc."""
        return list(self._cot_bat_buoc)

    @property
    def cach_xu_ly(self) -> str:
        """Tra ve cach xu ly o thieu."""
        return self._cach_xu_ly

    @property
    def so_dong_da_bo(self) -> int:
        """Tra ve so dong bi loai vi thieu cot bat buoc o lan ap_dung gan nhat."""
        return self._so_dong_da_bo

    @property
    def so_o_da_dien(self) -> dict[str, int]:
        """Tra ve so o da dien hoac thay moi cot o lan ap_dung gan nhat."""
        return dict(self._so_o_da_dien)

    def lay_tu_dien_thay_the(self, cot: str) -> dict[object, object] | None:
        """Lay tu dien thay the cua mot cot.

        Tham so:
            cot: ten cot bat buoc.

        Tra ve:
            Ban sao tu dien gia tri cu -> gia tri moi, hoac None neu cot khong co tu dien.
        """
        bang = self._tu_dien_thay_the.get(cot)
        return None if bang is None else dict(bang)

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Xu ly o thieu o cac cot bat buoc theo cach_xu_ly.

        Tham so:
            df: bang du lieu dau vao; khong bi sua truc tiep.

        Tra ve:
            Bang moi; o thieu ngam da doi thanh NaN, roi bi loai dong hoac duoc dien.

        Ngoai le:
            ThieuCotError: khi mot cot bat buoc, mac dinh hoac tu dien khong co trong df.
        """
        _kiem_tra_cot(df, self._cot_can_co(), "BuocXuLyThieu")
        ket_qua = df.copy()
        self._so_dong_da_bo = 0
        self._so_o_da_dien = {}
        for cot in self._cot_bat_buoc:
            serie = ket_qua[cot]
            if self._cach_xu_ly == "tu_dien_thay_the" and cot in self._tu_dien_thay_the:
                bang = self._tu_dien_thay_the[cot]
                co_trong_tu_dien = serie.map(lambda x: isinstance(x, str) and x in bang)
                serie = serie.map(lambda x: bang[x] if isinstance(x, str) and x in bang else x)
                self._so_o_da_dien[cot] = int(co_trong_tu_dien.sum())
            serie = serie.mask(_mat_na_thieu(serie, self._gia_tri_ngam))   # thieu ngam -> NaN
            if self._cach_xu_ly == "gia_tri_mac_dinh" and cot in self._gia_tri_mac_dinh:
                self._so_o_da_dien[cot] = int(serie.isna().sum())
                serie = serie.fillna(self._gia_tri_mac_dinh[cot])
            ket_qua[cot] = serie
        if self._cach_xu_ly == "loai_bo":
            con_du = ket_qua[self._cot_bat_buoc].notna().all(axis=1)
            self._so_dong_da_bo = int((~con_du).sum())
            ket_qua = ket_qua[con_du].reset_index(drop=True)
        return ket_qua

    def dem_van_de(self, df: pd.DataFrame) -> int:
        """Dem so o thieu (NaN hoac thieu ngam) o cac cot bat buoc.

        Tham so:
            df: bang can dem; khong bi sua.

        Tra ve:
            Tong so o thieu o cac cot bat buoc.

        Ngoai le:
            ThieuCotError: khi mot cot bat buoc khong co trong df.
        """
        _kiem_tra_cot(df, self._cot_bat_buoc, "BuocXuLyThieu")
        return int(sum(_mat_na_thieu(df[cot], self._gia_tri_ngam).sum()
                       for cot in self._cot_bat_buoc))

    def dong_van_de(self, df: pd.DataFrame) -> list:
        """Liet ke nhan chi muc cac dong thieu it nhat mot cot bat buoc.

        Tham so:
            df: bang can kiem tra; khong bi sua.

        Tra ve:
            Danh sach nhan chi muc cac dong co o thieu o cot bat buoc.

        Ngoai le:
            ThieuCotError: khi mot cot bat buoc khong co trong df.
        """
        _kiem_tra_cot(df, self._cot_bat_buoc, "BuocXuLyThieu")
        thieu = np.zeros(len(df), dtype=bool)
        for cot in self._cot_bat_buoc:
            thieu |= _mat_na_thieu(df[cot], self._gia_tri_ngam).to_numpy()
        return df.index[thieu].tolist()

    def _cot_can_co(self) -> list[str]:
        """Moi cot ma buoc nay doc: bat buoc, co gia tri mac dinh, co tu dien."""
        return list(dict.fromkeys(
            self._cot_bat_buoc + list(self._gia_tri_mac_dinh) + list(self._tu_dien_thay_the)))

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(cot_bat_buoc={self._cot_bat_buoc!r}, "
                f"cach_xu_ly={self._cach_xu_ly!r}, gia_tri_mac_dinh={self._gia_tri_mac_dinh!r}, "
                f"tu_dien_thay_the={self._tu_dien_thay_the!r})")

# ---------------------------------------------------------------- chuoi cac buoc
class BoLamSach:
    """Chuoi cac buoc lam sach, ap dung lan luot theo thu tu."""

    # Thu tu co dinh: ep kieu truoc, roi chuan hoa, bo trung, cuoi cung moi xu ly thieu.
    CAC_BUOC_THEO_THU_TU = (("ep_kieu", BuocEpKieu, True),
                            ("chuan_hoa_danh_muc", BuocChuanHoaDanhMuc, False),
                            ("bo_trung", BuocBoTrung, False),
                            ("xu_ly_thieu", BuocXuLyThieu, True))

    def __init__(self, buoc: list[BuocLamSach]) -> None:
        """Khoi tao bo lam sach.

        Tham so:
            buoc: danh sach cac buoc, ap dung theo thu tu.

        Ngoai le:
            LoiCauHinh: khi danh sach rong hoac co phan tu khong phai BuocLamSach.
        """
        if not buoc:
            raise LoiCauHinh("BoLamSach: phai co it nhat mot buoc lam sach")
        for mot_buoc in buoc:
            if not isinstance(mot_buoc, BuocLamSach):
                raise LoiCauHinh(f"BoLamSach: moi phan tu phai la BuocLamSach, "
                                 f"nhan duoc {type(mot_buoc).__name__!r}")
        self._buoc = list(buoc)

    @classmethod
    def tu_cau_hinh(cls, cau_hinh: CauHinh) -> "BoLamSach":
        """Dung bo lam sach tu muc `lam_sach` trong cau_hinh.yaml.

        Tham so:
            cau_hinh: doi tuong CauHinh da kiem tra.

        Tra ve:
            BoLamSach gom cac buoc duoc khai bao, theo thu tu co dinh cua CAC_BUOC_THEO_THU_TU.

        Ngoai le:
            LoiCauHinh: khi mot muc khong phai tu dien, thieu tham so, thua tham so,
                hoac khong khai bao buoc nao.
        """
        muc = cau_hinh.lam_sach
        gia_tri_ngam = tuple(muc.get("gia_tri_thieu_ngam", ()))
        cac_buoc = []
        for ten, lop, can_gia_tri_ngam in cls.CAC_BUOC_THEO_THU_TU:
            if ten not in muc:
                continue
            if not isinstance(muc[ten], dict):
                raise LoiCauHinh(f"lam_sach.{ten} phai la tu dien tham so")
            tham_so = dict(muc[ten])
            if can_gia_tri_ngam:
                tham_so.setdefault("gia_tri_ngam", gia_tri_ngam)
            try:
                cac_buoc.append(lop(**tham_so))
            except TypeError as loi:
                raise LoiCauHinh(f"lam_sach.{ten}: tham so khong hop le ({loi})") from loi
        return cls(cac_buoc)

    @property
    def buoc(self) -> list[BuocLamSach]:
        """Tra ve ban sao danh sach cac buoc."""
        return list(self._buoc)

    def ap_dung(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ap dung lan luot cac buoc va ghi nhat ky so dong vao/ra cua tung buoc.

        Tham so:
            df: bang du lieu dau vao; khong bi sua truc tiep.

        Tra ve:
            Bang moi da qua moi buoc.

        Ngoai le:
            ThieuCotError: khi mot buoc can cot ma bang khong co.
        """
        ket_qua = df.copy()
        for mot_buoc in self._buoc:
            so_dong_vao = len(ket_qua)
            ket_qua = mot_buoc.ap_dung(ket_qua)
            NHAT_KY.info("%r: vao=%d ra=%d bi_loai=%d", mot_buoc, so_dong_vao, len(ket_qua),
                         so_dong_vao - len(ket_qua))
        return ket_qua

    def dong_van_de(self, df: pd.DataFrame) -> dict[str, list]:
        """Cho biet dong nao (theo nhan chi muc) bi tung buoc danh dau la co van de.

        Tham so:
            df: bang can kiem tra, thuong la bang truoc khi lam sach; khong bi sua.

        Tra ve:
            Tu dien ten khoa thong ke -> danh sach nhan chi muc cac dong co van de.

        Ngoai le:
            ThieuCotError: khi mot buoc can cot ma bang khong co.
        """
        return {b.KHOA_THONG_KE: b.dong_van_de(df) for b in self._buoc}

    def __len__(self) -> int:
        return len(self._buoc)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(buoc={self._buoc!r})"

# ---------------------------------------------------------------- thong ke
class ThongKeLamSach:
    """Doi chieu bang truoc va sau lam sach: moi buoc cua BoLamSach tu dem phan no xu ly."""

    def __init__(self, bo_lam_sach: BoLamSach) -> None:
        """Khoi tao bo thong ke (quan he chua: dung cac buoc cua bo_lam_sach de dem).

        Tham so:
            bo_lam_sach: bo lam sach da duoc dung de tao bang `sau`.
        """
        self._bo_lam_sach = bo_lam_sach

    @property
    def bo_lam_sach(self) -> BoLamSach:
        """Tra ve bo lam sach dang dung de dem."""
        return self._bo_lam_sach

    def so_sanh(self, truoc: pd.DataFrame, sau: pd.DataFrame) -> dict[str, int]:
        """Dem so o/dong da duoc xu ly giua bang truoc va bang sau.

        Tham so:
            truoc: bang truoc khi lam sach.
            sau: bang sau khi lam sach.

        Tra ve:
            Tu dien dung bon khoa KHOA_THONG_KE, moi khoa la mot so nguyen khong am:
            so van de o `truoc` tru so van de con lai o `sau`.

        Ngoai le:
            ThieuCotError: khi truoc hoac sau thieu mot cot ma mot buoc can.
        """
        ket_qua = dict.fromkeys(KHOA_THONG_KE, 0)
        for mot_buoc in self._bo_lam_sach.buoc:
            khac = mot_buoc.dem_van_de(truoc) - mot_buoc.dem_van_de(sau)
            ket_qua[mot_buoc.KHOA_THONG_KE] += max(0, int(khac))
        return ket_qua

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._bo_lam_sach!r})"


# ---------------------------------------------------------
def _doc_cau_hinh_mac_dinh() -> CauHinh:
    """Doc cau_hinh.yaml o thu muc dang chay; neu khong co thi doc o thu muc goc cua kho."""
    tep = Path("cau_hinh.yaml")
    if not tep.is_file():
        tep = Path(__file__).resolve().parents[2] / "cau_hinh.yaml"
    return CauHinh.tu_tep(tep)


def lam_sach(df: pd.DataFrame) -> pd.DataFrame:
    """Lam sach mot bang du lieu theo cac buoc khai bao trong cau_hinh.yaml.

    Tham so:
        df: bang du lieu da ghep; khong bi sua truc tiep.

    Tra ve:
        Bang moi da qua cac buoc lam sach.

    Ngoai le:
        LoiCauHinh: khi cau_hinh.yaml khong khai bao buoc lam sach nao hoac khai bao sai.
        ThieuCotError: khi mot cot can thiet khong co trong df.
    """
    return BoLamSach.tu_cau_hinh(_doc_cau_hinh_mac_dinh()).ap_dung(df)


def thong_ke_lam_sach(truoc: pd.DataFrame, sau: pd.DataFrame) -> dict[str, int]:
    """Thong ke luong du lieu da xu ly giua bang truoc va bang sau khi lam sach.

    Tham so:
        truoc: bang truoc khi lam sach.
        sau: bang sau khi lam sach.

    Tra ve:
        Tu dien dung bon khoa "gia_tri_thieu", "ban_ghi_trung", "kieu_sai",
        "danh_muc_chuan_hoa"; moi khoa ung voi mot so nguyen (so o hoac so dong da xu ly).

    Ngoai le:
        ThieuCotError: khi truoc hoac sau thieu mot cot can dem.
        LoiCauHinh: khi cau_hinh.yaml khai bao buoc lam sach sai.
    """
    bo_lam_sach = BoLamSach.tu_cau_hinh(_doc_cau_hinh_mac_dinh())
    return ThongKeLamSach(bo_lam_sach).so_sanh(truoc, sau)

