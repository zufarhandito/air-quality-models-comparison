"""Station metadata and geographic coordinates for the 12 UCI Beijing monitoring sites."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StationInfo:
    """Metadata for a single air-quality monitoring station."""

    name: str
    latitude: float
    longitude: float
    csv_filename: str


# Official 12 UCI Beijing Multi-Site Air Quality Dataset stations (2013-2017)
# Alphabetical order (Station 0 = Aotizhongxin, ..., Station 3 = Dongsi, ..., Station 11 = Wanshouxigong).
# Coordinates yield N=12 nodes, 35 undirected edges (82 directed incl. self-loops) at Haversine d < 30.0 km
# matching Chauhan et al. (2026, Scientific Reports) Section 4.4 & Figure 1.
BEIJING_STATIONS: tuple[StationInfo, ...] = (
    StationInfo("Aotizhongxin", 39.982, 116.397, "PRSA_Data_Aotizhongxin_20130301-20170228.csv"),
    StationInfo("Changping", 40.217, 116.230, "PRSA_Data_Changping_20130301-20170228.csv"),
    StationInfo("Dingling", 40.292, 116.220, "PRSA_Data_Dingling_20130301-20170228.csv"),
    StationInfo("Dongsi", 39.929, 116.417, "PRSA_Data_Dongsi_20130301-20170228.csv"),
    StationInfo("Guanyuan", 39.929, 116.339, "PRSA_Data_Guanyuan_20130301-20170228.csv"),
    StationInfo("Gucheng", 39.914, 116.184, "PRSA_Data_Gucheng_20130301-20170228.csv"),
    StationInfo("Huairou", 40.328, 116.628, "PRSA_Data_Huairou_20130301-20170228.csv"),
    StationInfo("Nongzhanguan", 39.937, 116.461, "PRSA_Data_Nongzhanguan_20130301-20170228.csv"),
    StationInfo("Shunyi", 40.127, 116.655, "PRSA_Data_Shunyi_20130301-20170228.csv"),
    StationInfo("Tiantan", 39.886, 116.407, "PRSA_Data_Tiantan_20130301-20170228.csv"),
    StationInfo("Wanliu", 39.987, 116.287, "PRSA_Data_Wanliu_20130301-20170228.csv"),
    StationInfo("Wanshouxigong", 39.878, 116.352, "PRSA_Data_Wanshouxigong_20130301-20170228.csv"),
)


def get_beijing_coordinates() -> list[tuple[float, float]]:
    """Return list of (latitude, longitude) tuples for all 12 Beijing stations."""
    return [(s.latitude, s.longitude) for s in BEIJING_STATIONS]


def get_beijing_station_names() -> list[str]:
    """Return ordered list of all 12 Beijing station names."""
    return [s.name for s in BEIJING_STATIONS]


# Yogyakarta 3-station scraped monitoring network (data/scrapped/03_metadata/stations_metadata.json)
# Pairwise Haversine distances:
#   BMKG Sleman <-> DTETI UGM: 4.36 km
#   DTETI UGM <-> Amaranta Prambanan: 14.72 km
#   BMKG Sleman <-> Amaranta Prambanan: 17.22 km
# All < 30.0 km -> complete 3-node spatial graph (3 undirected, 9 directed edges incl. self-loops).
JOGJA_STATIONS: tuple[StationInfo, ...] = (
    StationInfo("BMKG Sleman", -7.7310, 110.3540, "bmkg_sleman_new.csv"),
    StationInfo("DTETI UGM", -7.7660, 110.3718, "dteti_ugm_new.csv"),
    StationInfo("Amaranta Prambanan", -7.7697, 110.5053, "amaranta_prambanan_new.csv"),
)


def get_jogja_coordinates() -> list[tuple[float, float]]:
    """Return list of (latitude, longitude) tuples for all 3 Yogyakarta stations."""
    return [(s.latitude, s.longitude) for s in JOGJA_STATIONS]


def get_jogja_station_names() -> list[str]:
    """Return ordered list of all 3 Yogyakarta station names."""
    return [s.name for s in JOGJA_STATIONS]
