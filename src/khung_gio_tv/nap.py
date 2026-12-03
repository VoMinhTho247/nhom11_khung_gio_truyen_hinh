"""Cac bo nap du lieu: moi bo doc MOT nguon ra MOT bang. BoGhepBang ghep cac bang lai.

Quy uoc:
  - Bo nap KHONG ghi tep va KHONG ep kieu (ep kieu la viec cua lam_sach).
  - Sau khi nap, ten cot la ten chuan (lay tu doi_ten_cot trong cau_hinh.yaml).
  - Moi bo nap de lai thuoc tinh ket_qua (KetQuaGiaiDoan) sau khi doc xong.
"""
import csv
import json
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from .lop_co_so import KetQuaGiaiDoan, LoiGhepBang, LoiNguon, ThieuCotError


class BoNapDuLieu(ABC):
    """Khuon chung: bo nap nao cung co doc() tra ve mot bang (DataFrame)."""

    CAC_COT: dict[str, str] = {}   # ten cot goc -> ten chuan (mac dinh, lop con khai bao)

    def __init__(self, duong_dan, doi_ten_cot: dict[str, str] | None = None):
        self.duong_dan = Path(duong_dan)
        self.bang_ten_cot = dict(doi_ten_cot or self.CAC_COT)
        self.ket_qua: KetQuaGiaiDoan | None = None   # duoc dien sau khi doc()

    @abstractmethod
    def doc(self) -> pd.DataFrame:
        """Doc nguon va tra ve bang voi ten cot chuan. Lop con bat buoc phai viet."""

    # ---- ham ho tro dung chung cho cac lop con ----
    def _kiem_tra_ton_tai(self) -> None:
        if not self.duong_dan.exists():
            raise LoiNguon(f"Khong tim thay nguon: {self.duong_dan}")

    def _kiem_tra_cot(self, cac_cot_co: list[str], cac_cot_bat_buoc: list[str]) -> None:
        """Bao ThieuCotError neu thieu cot bat buoc, ghi ro tep va ten cot."""
        thieu = [cot for cot in cac_cot_bat_buoc if cot not in cac_cot_co]
        if thieu:
            raise ThieuCotError(f"{self.duong_dan}: thieu cot bat buoc {thieu}")

    def _kiem_tra_cot_tsv(self, cac_cot_bat_buoc: list[str]) -> None:
        """Chi doc dong tieu de cua tep TSV de kiem tra cot, truoc khi doc ca tep."""
        try:
            tieu_de = pd.read_csv(self.duong_dan, sep="\t", nrows=0, quoting=csv.QUOTE_NONE)
        except pd.errors.EmptyDataError as loi:
            raise ThieuCotError(f"{self.duong_dan}: tep rong, khong co dong tieu de") from loi
        self._kiem_tra_cot(list(tieu_de.columns), cac_cot_bat_buoc)

    def doi_ten_cot(self, bang: pd.DataFrame) -> pd.DataFrame:
        """Chi giu cac cot trong bang_ten_cot (theo thu tu do), doi ten goc -> ten chuan.

        Cot nao khong co trong bang se duoc tao ra voi gia tri trong, de ten cot luon on dinh.
        """
        return bang.reindex(columns=list(self.bang_ten_cot)).rename(columns=self.bang_ten_cot)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self.duong_dan)!r})"


class BoNapTvmaze(BoNapDuLieu):
    """Doc JSON TVmaze (mot tep, hoac ca thu muc shows_page_*.json) va lam phang."""

    CAC_COT = {   # ten trong JSON da lam phang -> ten chuan
        "id": "ma_tvmaze", "name": "ten_tvmaze", "status": "trang_thai", "type": "loai_show",
        "language": "ngon_ngu", "genres": "the_loai_tvmaze", "premiered": "ngay_cong_chieu",
        "ended": "ngay_ket_thuc", "runtime": "thoi_luong_tvmaze", "schedule.time": "gio_phat",
        "schedule.days": "cac_ngay_phat", "rating.average": "diem_tvmaze",
        "network.name": "ten_mang", "network.country.name": "quoc_gia_mang",
        "externals.imdb": "ma_imdb",
    }
    COT_BAT_BUOC = ["id", "externals.imdb", "schedule.time", "schedule.days"]

    def doc(self) -> pd.DataFrame:
        self._kiem_tra_ton_tai()
        if self.duong_dan.is_dir():
            cac_tep = sorted(self.duong_dan.glob("shows_page_*.json"))
        else:
            cac_tep = [self.duong_dan]
        if not cac_tep:
            raise LoiNguon(f"Thu muc khong co tep shows_page_*.json: {self.duong_dan}")

        cac_show = []
        for tep in cac_tep:
            try:
                cac_show.extend(json.loads(tep.read_text(encoding="utf-8")))
            except (ValueError, OSError, TypeError) as loi:
                raise LoiNguon(f"Khong doc duoc JSON: {tep} ({loi})") from loi

        bang_phang = pd.json_normalize(cac_show)
        self._kiem_tra_cot(list(bang_phang.columns), self.COT_BAT_BUOC)
        bang = self.doi_ten_cot(bang_phang)
        self.ket_qua = KetQuaGiaiDoan("nap_tvmaze", len(bang), len(bang))
        return bang


class BoNapDiemImdb(BoNapDuLieu):
    """Doc title.ratings (.tsv hoac .tsv.gz): diem trung binh va so phieu."""

    CAC_COT = {"tconst": "ma_imdb", "averageRating": "diem_imdb", "numVotes": "so_phieu"}

    def doc(self) -> pd.DataFrame:
        self._kiem_tra_ton_tai()
        self._kiem_tra_cot_tsv(list(self.bang_ten_cot))
        bang_goc = pd.read_csv(self.duong_dan, sep="\t", usecols=list(self.bang_ten_cot),
                               na_values=["\\N"], keep_default_na=False)
        bang = self.doi_ten_cot(bang_goc)
        self.ket_qua = KetQuaGiaiDoan("nap_diem_imdb", len(bang), len(bang))
        return bang


class BoNapCoBanImdb(BoNapDuLieu):
    """Doc title.basics (.tsv hoac .tsv.gz) theo khoi (chunksize), chi giu cac loai tieu de can."""

    CAC_COT = {
        "tconst": "ma_imdb", "titleType": "loai_tieu_de", "primaryTitle": "ten_imdb",
        "startYear": "nam_bat_dau", "endYear": "nam_ket_thuc",
        "runtimeMinutes": "thoi_luong_imdb", "genres": "the_loai_imdb",
    }

    def __init__(self, duong_dan, loai_giu=("tvSeries", "tvMiniSeries"),
                 kich_thuoc_khoi=500_000, doi_ten_cot=None):
        super().__init__(duong_dan, doi_ten_cot)
        self.loai_giu = tuple(loai_giu)
        self.kich_thuoc_khoi = kich_thuoc_khoi

    def doc(self) -> pd.DataFrame:
        self._kiem_tra_ton_tai()
        self._kiem_tra_cot_tsv(list(self.bang_ten_cot))
        tong_so_dong = 0
        cac_khoi_giu = []
        # QUOTE_NONE: tieu de IMDb co the chua dau nhay le, de mac dinh se doc sai dong.
        cac_khoi = pd.read_csv(
            self.duong_dan, sep="\t", usecols=list(self.bang_ten_cot), dtype=str,
            na_values=["\\N"], keep_default_na=False, quoting=csv.QUOTE_NONE,
            chunksize=self.kich_thuoc_khoi)
        for khoi in cac_khoi:
            tong_so_dong += len(khoi)
            cac_khoi_giu.append(khoi[khoi["titleType"].isin(self.loai_giu)])
        if cac_khoi_giu:
            bang_goc = pd.concat(cac_khoi_giu, ignore_index=True)
        else:   # tep chi co dong tieu de
            bang_goc = pd.DataFrame(columns=list(self.bang_ten_cot), dtype=str)
        bang = self.doi_ten_cot(bang_goc)
        self.ket_qua = KetQuaGiaiDoan(
            "nap_co_ban_imdb", tong_so_dong, len(bang),
            {"khong_thuoc_loai_giu": tong_so_dong - len(bang)})
        return bang


class BoNapLoaiMang(BoNapDuLieu):
    """Doc bang tra loai mang (Broadcast / Cable) trong data/external/."""

    CAC_COT = {"ten_mang": "ten_mang", "loai_mang": "loai_mang"}

    def doc(self) -> pd.DataFrame:
        self._kiem_tra_ton_tai()
        try:
            tieu_de = pd.read_csv(self.duong_dan, nrows=0, encoding="utf-8")
            self._kiem_tra_cot(list(tieu_de.columns), list(self.bang_ten_cot))
            bang_goc = pd.read_csv(self.duong_dan, encoding="utf-8", dtype=str,
                                   keep_default_na=False)
        except pd.errors.EmptyDataError as loi:
            raise ThieuCotError(f"{self.duong_dan}: tep rong, khong co dong tieu de") from loi
        bang = self.doi_ten_cot(bang_goc)
        for ten_cot in bang.columns:
            bang[ten_cot] = bang[ten_cot].str.strip()
        khoa_so_sanh = bang["ten_mang"].str.lower()
        trung = bang.loc[khoa_so_sanh.duplicated(keep=False), "ten_mang"].unique().tolist()
        if trung:
            raise LoiNguon(f"{self.duong_dan}: ten_mang bi trung trong bang tra: {trung}")
        self.ket_qua = KetQuaGiaiDoan("nap_loai_mang", len(bang), len(bang))
        return bang


class BoGhepBang:
    """Quan he chua: nhan cac bo nap qua __init__ roi ghep theo ma_imdb (va ten_mang).

    Giu moi series TVmaze (ghep trai): show khong co ma IMDb hoac khong khop thi cot IMDb de trong.
    Ten mang so sanh khong phan biet hoa thuong (STARZ khop voi Starz).
    """

    def __init__(self, bo_tvmaze: BoNapDuLieu, bo_co_ban: BoNapDuLieu, bo_diem: BoNapDuLieu,
                 bo_loai_mang: BoNapDuLieu | None = None):
        self.bo_tvmaze, self.bo_co_ban, self.bo_diem = bo_tvmaze, bo_co_ban, bo_diem
        self.bo_loai_mang = bo_loai_mang
        self.thong_ke: dict[str, int] = {}
        self.ket_qua: KetQuaGiaiDoan | None = None
        self._bang: pd.DataFrame | None = None

    def ghep(self) -> pd.DataFrame:
        tvmaze = self.bo_tvmaze.doc()
        co_ban = self.bo_co_ban.doc()
        diem = self.bo_diem.doc()
        try:
            gop = (tvmaze.merge(co_ban, on="ma_imdb", how="left", validate="many_to_one")
                         .merge(diem, on="ma_imdb", how="left", validate="many_to_one"))
            if self.bo_loai_mang is not None:
                gop = self._ghep_loai_mang(gop, self.bo_loai_mang.doc())
        except pd.errors.MergeError as loi:   # khoa o bang ben phai bi trung -> ghep se nhan doi dong
            raise LoiGhepBang(f"Khong ghep duoc: {loi}") from loi

        self.thong_ke = {
            "series_tvmaze": len(tvmaze),
            "co_ma_imdb": int(tvmaze["ma_imdb"].notna().sum()),
            "khop_co_ban": int(gop["loai_tieu_de"].notna().sum()),
            "khop_diem": int(gop["diem_imdb"].notna().sum()),
            "dong_sau_ghep": len(gop),
        }
        if self.bo_loai_mang is not None:
            self.thong_ke["khop_loai_mang"] = int(gop["loai_mang"].notna().sum())
        self.ket_qua = KetQuaGiaiDoan("ghep_bang", len(tvmaze), len(gop))
        self._bang = gop
        return gop

    @staticmethod
    def _ghep_loai_mang(gop: pd.DataFrame, bang_tra: pd.DataFrame) -> pd.DataFrame:
        """Ghep loai mang theo ten mang viet thuong, roi bo cot khoa tam."""
        gop = gop.assign(_khoa_mang=gop["ten_mang"].str.strip().str.lower())
        bang_tra = bang_tra.drop(columns=["ten_mang"]).assign(
            _khoa_mang=bang_tra["ten_mang"].str.lower())
        gop = gop.merge(bang_tra, on="_khoa_mang", how="left", validate="many_to_one")
        return gop.drop(columns=["_khoa_mang"])

    def __len__(self) -> int:
        return 0 if self._bang is None else len(self._bang)

    def __repr__(self) -> str:
        return f"BoGhepBang({self.bo_tvmaze!r}, {self.bo_co_ban!r}, {self.bo_diem!r})"


# ------------------------------------------------------------------ ham cong khai
def _chon_bo_nap(duong_dan: Path) -> BoNapDuLieu:
    """Nhan dien loai nguon tu duong dan (thu muc/tep/ten/tieu de cot) va tao bo nap tuong ung."""
    if duong_dan.is_dir():
        if any(duong_dan.glob("shows_page_*.json")):
            return BoNapTvmaze(duong_dan)
        raise LoiNguon(f"Thu muc khong co tep shows_page_*.json nen khong nhan dien duoc: {duong_dan}")
    ten = duong_dan.name.lower()
    if ten.endswith(".json"):
        return BoNapTvmaze(duong_dan)
    if ten.endswith(".csv"):
        return BoNapLoaiMang(duong_dan)
    if ten.endswith((".tsv", ".tsv.gz")):
        try:
            cac_cot = list(pd.read_csv(duong_dan, sep="\t", nrows=0, quoting=csv.QUOTE_NONE).columns)
        except pd.errors.EmptyDataError as loi:
            raise ThieuCotError(f"{duong_dan}: tep rong, khong co dong tieu de") from loi
        if "titleType" in cac_cot:
            return BoNapCoBanImdb(duong_dan)
        if "averageRating" in cac_cot:
            return BoNapDiemImdb(duong_dan)
        raise LoiNguon(f"{duong_dan}: tep TSV khong phai title.basics hay title.ratings")
    raise LoiNguon(f"{duong_dan}: khong nhan dien duoc dinh dang (can thu muc JSON, .json, .csv, .tsv, .tsv.gz)")


def nap_du_lieu(duong_dan) -> pd.DataFrame:
    """Nap mot nguon du lieu thanh bang, tu nhan dien loai nguon. Khong ghi tep.

    Args:
        duong_dan: thu muc cac trang shows_page_*.json, hoac mot tep .json / .csv / .tsv / .tsv.gz.

    Returns:
        DataFrame voi ten cot chuan cua nguon do.

    Raises:
        LoiNguon: duong dan khong ton tai hoac khong nhan dien duoc loai nguon.
        ThieuCotError: nguon thieu cot bat buoc hoac rong.
    """
    duong_dan = Path(duong_dan)
    if not duong_dan.exists():
        raise LoiNguon(f"Khong tim thay nguon: {duong_dan}")
    return _chon_bo_nap(duong_dan).doc()
