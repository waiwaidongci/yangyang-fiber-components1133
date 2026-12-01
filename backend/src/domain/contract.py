"""Input contract for 纸纤维近红外解混."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-fiber-components'
TITLE = '纸纤维近红外解混'
METHOD = '非负矩阵分解 NMF'
TEAM = '清屿再生纸原料实验线'
WORKFLOW = '采集五个非负波段反射率，识别混合原料的谱形变化和难分离试样。'
DOWNSTREAM = '把谱基、每个包料的成分权重和待复扫袋号交给原料质检。'
RESOURCE = 'fiber-spectra'
SAMPLE_FILE = 'recovered-fiber-m04.csv'
MIN_ROWS = 35


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    nir_940: float = Field(ge=0, le=100)
    nir_1050: float = Field(ge=0, le=100)
    nir_1200: float = Field(ge=0, le=100)
    nir_1450: float = Field(ge=0, le=100)
    nir_1650: float = Field(ge=0, le=100)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    components: int = Field(2, ge=1, le=4)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
