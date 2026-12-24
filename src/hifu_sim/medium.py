"""Material library and heterogeneous medium maps."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np

from .grid import FloatArray, Grid

#: dB per neper (20 / ln 10).
DB_PER_NEPER = 8.685889638065035


@dataclass(frozen=True)
class Material:
    """Acoustic and thermal properties of one tissue type.

    Attenuation follows a power law ``alpha(f) = alpha0 * f_MHz**y`` with ``alpha0`` in
    dB/(cm MHz^y). Thermal properties are used only by the Pennes post-processing.
    """

    name: str
    sound_speed: float  # m/s
    density: float  # kg/m^3
    alpha0: float  # dB/(cm MHz^y)
    alpha_power: float = 1.0
    thermal_conductivity: float = 0.5  # W/(m K)
    specific_heat: float = 3600.0  # J/(kg K)
    perfusion: float = 0.0  # blood perfusion rate, kg/(m^3 s)
    b_over_a: float = 5.0  # nonlinearity parameter B/A (used only by nonlinear runs)

    @property
    def nonlinearity(self) -> float:
        """Coefficient of nonlinearity ``beta = 1 + B / (2 A)``."""
        return 1.0 + 0.5 * self.b_over_a

    def alpha_np_per_m(self, frequency: float) -> float:
        """Amplitude attenuation coefficient at ``frequency`` [Np/m]."""
        return db_cm_to_np_m(self.alpha0 * (frequency / 1e6) ** self.alpha_power)


def db_cm_to_np_m(alpha_db_cm: float) -> float:
    """Convert an attenuation in dB/cm to Np/m."""
    return alpha_db_cm * 100.0 / DB_PER_NEPER


# Representative values, rounded, of the kind tabulated in Duck (1990) and the
# IT'IS tissue database. They are meant for qualitative studies, not treatment planning.
MATERIALS: dict[str, Material] = {
    "water": Material(
        "water", 1500.0, 1000.0, 0.0022, 2.0,
        thermal_conductivity=0.6, specific_heat=4180.0, perfusion=0.0, b_over_a=5.2,
    ),
    "soft_tissue": Material(
        "soft_tissue", 1540.0, 1050.0, 0.6, 1.1,
        thermal_conductivity=0.52, specific_heat=3600.0, perfusion=0.5, b_over_a=6.6,
    ),
    "fat": Material(
        "fat", 1450.0, 920.0, 0.5, 1.0,
        thermal_conductivity=0.21, specific_heat=2350.0, perfusion=0.3, b_over_a=9.9,
    ),
    "bone": Material(
        "bone", 2800.0, 1850.0, 8.0, 1.0,
        thermal_conductivity=0.32, specific_heat=1300.0, perfusion=0.1, b_over_a=7.0,
    ),
}


#: Marczak (1997) fit of the sound speed of pure water [m/s] against temperature [degC],
#: valid 0-95 degC at atmospheric pressure; coefficients of T**0 ... T**5.
MARCZAK_COEFFICIENTS = (
    1.402385e3, 5.038813, -5.799136e-2, 3.287156e-4, -1.398845e-6, 2.787860e-9,
)

#: Measured sound-speed slopes of tissue against temperature:
#: material -> (slope [m/s/K], lowest and highest temperature [degC] of the data).
#: soft_tissue: rabbit and beef liver, 1571 -> 1582 m/s from 37 to 50 degC
#: (Ghoshal et al., J. Acoust. Soc. Am. 130, 2203, 2011).
SOUND_SPEED_SLOPES: dict[str, tuple[float, float, float]] = {
    "soft_tissue": (11.0 / 13.0, 37.0, 50.0),
}


def water_sound_speed(temperature: FloatArray | float) -> FloatArray:
    """Sound speed of pure water [m/s] at ``temperature`` [degC] (Marczak, 1997).

    Temperatures outside the fit's 0-95 degC range are clipped to it.
    """
    t = np.clip(np.asarray(temperature, dtype=np.float64), 0.0, 95.0)
    return np.asarray(np.polynomial.polynomial.polyval(t, MARCZAK_COEFFICIENTS), dtype=np.float64)


def sound_speed_at_temperature(
    medium: Medium,
    temperature: FloatArray | float,
    reference_temperature: float,
    slopes: Mapping[str, float] | None = None,
) -> FloatArray:
    """Sound-speed map of ``medium`` once heated from ``reference_temperature``.

    ``medium.sound_speed`` is taken as the speed at ``reference_temperature``.

    * water follows Marczak's fit (:func:`water_sound_speed`),
    * materials in :data:`SOUND_SPEED_SLOPES` change linearly over the temperature range
      of the measurements and keep the value at its ends outside it,
    * ``slopes`` (material name -> m/s/K) replaces both for the materials it names and is
      applied linearly at every temperature,
    * every other material keeps its sound speed.
    """
    temp = np.broadcast_to(np.asarray(temperature, dtype=np.float64), medium.sound_speed.shape)
    t_ref = float(reference_temperature)
    out = medium.sound_speed.copy()
    user = dict(slopes or {})
    for index, name in enumerate(medium.material_names):
        cells = medium.labels == index
        if not np.any(cells):
            continue
        t = temp[cells]
        if name in user:
            out[cells] += user[name] * (t - t_ref)
        elif name == "water":
            out[cells] += water_sound_speed(t) - water_sound_speed(t_ref)
        elif name in SOUND_SPEED_SLOPES:
            slope, lo, hi = SOUND_SPEED_SLOPES[name]
            out[cells] += slope * (np.clip(t, lo, hi) - np.clip(t_ref, lo, hi))
    return out


def get_material(name_or_material: str | Material) -> Material:
    if isinstance(name_or_material, Material):
        return name_or_material
    try:
        return MATERIALS[name_or_material]
    except KeyError:
        known = ", ".join(sorted(MATERIALS))
        raise ValueError(f"unknown material {name_or_material!r}; known: {known}") from None


@dataclass(frozen=True)
class Region:
    """A geometric region filled with one material.

    ``kind`` is one of

    * ``"layer"``: ``x_min <= x < x_max`` across the full lateral extent,
    * ``"rectangle"``: ``x_min <= x < x_max`` and ``y_min <= y < y_max``,
    * ``"circle"``: ``|r - center| <= radius``.
    """

    kind: Literal["layer", "rectangle", "circle"]
    material: str | Material
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0

    def mask(self, grid: Grid) -> np.ndarray:
        xx, yy = grid.mesh()
        if self.kind == "layer":
            return (xx >= self.x_min) & (xx < self.x_max)
        if self.kind == "rectangle":
            return (
                (xx >= self.x_min) & (xx < self.x_max) & (yy >= self.y_min) & (yy < self.y_max)
            )
        if self.kind == "circle":
            return (xx - self.center[0]) ** 2 + (yy - self.center[1]) ** 2 <= self.radius**2
        raise ValueError(f"unknown region kind {self.kind!r}")

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> Region:
        data = dict(d)
        kind = str(data.pop("kind", data.pop("shape", "")))
        if kind not in ("layer", "rectangle", "circle"):
            raise ValueError(f"region kind must be layer, rectangle or circle, got {kind!r}")
        if "material" not in data:
            raise ValueError(f"region of kind {kind!r} needs a material")
        material = str(data.pop("material"))
        kwargs: dict[str, object] = {}
        for key in ("x_min", "x_max", "y_min", "y_max", "radius"):
            if key in data:
                kwargs[key] = float(data.pop(key))  # type: ignore[arg-type]
        if "center" in data:
            center = cast("Sequence[float]", data.pop("center"))
            cx, cy = center
            kwargs["center"] = (float(cx), float(cy))
        if data:
            raise ValueError(f"unknown region keys: {sorted(data)}")
        return cls(kind=kind, material=material, **kwargs)  # type: ignore[arg-type]


@dataclass
class Medium:
    """Per-cell property maps, each of shape ``grid.shape``.

    ``alpha`` is the amplitude attenuation in Np/m *at the simulation frequency*.
    ``labels`` holds an integer material id per cell (index into ``material_names``).
    """

    sound_speed: FloatArray
    density: FloatArray
    alpha: FloatArray
    thermal_conductivity: FloatArray
    specific_heat: FloatArray
    perfusion: FloatArray
    labels: np.ndarray = field(repr=False)
    material_names: list[str] = field(default_factory=list)
    nonlinearity: FloatArray | None = None  # beta = 1 + B/2A per cell (None: water-like 3.6)
    alpha_power: FloatArray | None = None  # power-law exponent y per cell (None: 1.0)

    def __post_init__(self) -> None:
        shape = self.sound_speed.shape
        for name in ("density", "alpha", "thermal_conductivity", "specific_heat", "perfusion"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        if np.any(self.sound_speed <= 0) or np.any(self.density <= 0):
            raise ValueError("sound speed and density must be positive everywhere")
        if np.any(self.alpha < 0):
            raise ValueError("attenuation must be non-negative")
        if np.any(self.thermal_conductivity < 0) or np.any(self.perfusion < 0):
            raise ValueError("thermal conductivity and perfusion must be non-negative")
        if np.any(self.specific_heat <= 0):
            raise ValueError("specific heat must be positive everywhere")
        if self.nonlinearity is None:
            self.nonlinearity = np.full(shape, 1.0 + 0.5 * 5.2)
        elif self.nonlinearity.shape != shape:
            raise ValueError(f"nonlinearity has shape {self.nonlinearity.shape}, expected {shape}")
        if self.alpha_power is None:
            self.alpha_power = np.ones(shape)
        elif self.alpha_power.shape != shape:
            raise ValueError(f"alpha_power has shape {self.alpha_power.shape}, expected {shape}")

    @property
    def beta(self) -> FloatArray:
        """Coefficient of nonlinearity ``1 + B/2A`` per cell."""
        assert self.nonlinearity is not None
        return self.nonlinearity

    @property
    def c_max(self) -> float:
        return float(np.max(self.sound_speed))

    @property
    def c_min(self) -> float:
        return float(np.min(self.sound_speed))

    @property
    def impedance(self) -> FloatArray:
        return self.density * self.sound_speed

    @classmethod
    def homogeneous(
        cls, grid: Grid, material: str | Material = "water", frequency: float = 1e6
    ) -> Medium:
        return cls.from_regions(grid, material, (), frequency)

    @classmethod
    def uniform(
        cls,
        grid: Grid,
        sound_speed: float,
        density: float,
        alpha: float = 0.0,
        nonlinearity: float = 3.6,
        alpha_power: float = 1.0,
    ) -> Medium:
        """Uniform acoustic medium with attenuation ``alpha`` given directly in Np/m.

        ``nonlinearity`` is ``beta = 1 + B/2A`` (3.6 for water); it matters only for
        nonlinear simulations. ``alpha_power`` is the power-law exponent ``y`` of the
        attenuation, used only by ``Simulation(absorption="power_law")``.
        """
        full = np.full(grid.shape, 1.0)
        return cls(
            sound_speed=full * sound_speed,
            density=full * density,
            alpha=full * alpha,
            thermal_conductivity=full * 0.6,
            specific_heat=full * 4180.0,
            perfusion=full * 0.0,
            labels=np.zeros(grid.shape, dtype=np.int16),
            material_names=["custom"],
            nonlinearity=full * nonlinearity,
            alpha_power=full * alpha_power,
        )

    @classmethod
    def from_regions(
        cls,
        grid: Grid,
        background: str | Material,
        regions: Iterable[Region],
        frequency: float,
    ) -> Medium:
        """Paint ``regions`` (later ones on top) over a ``background`` material."""
        mats = [get_material(background)]
        labels = np.zeros(grid.shape, dtype=np.int16)
        for region in regions:
            mat = get_material(region.material)
            if mat not in mats:
                mats.append(mat)
            labels[region.mask(grid)] = mats.index(mat)

        def table(attr: str) -> FloatArray:
            values = np.array([getattr(m, attr) for m in mats], dtype=np.float64)
            return values[labels]

        alpha_values = np.array([m.alpha_np_per_m(frequency) for m in mats])
        return cls(
            sound_speed=table("sound_speed"),
            density=table("density"),
            alpha=alpha_values[labels],
            thermal_conductivity=table("thermal_conductivity"),
            specific_heat=table("specific_heat"),
            perfusion=table("perfusion"),
            labels=labels,
            material_names=[m.name for m in mats],
            nonlinearity=np.array([m.nonlinearity for m in mats])[labels],
            alpha_power=np.array([m.alpha_power for m in mats])[labels],
        )
