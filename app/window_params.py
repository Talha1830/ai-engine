from dataclasses import dataclass


@dataclass(frozen=True)
class WindowParams:
    min_candles: int
    forecast_steps: int
    forecast_interval_minutes: int
    momentum_period: int
    signal_strength_bars: int
    drift_per_step: float
    horizon_label: str
    momentum_threshold: float
    atr_sl_mult: float
    atr_tp_mult: float


def for_hours(data_hours: int) -> WindowParams:
    if data_hours <= 4:
        return WindowParams(
            min_candles=8,
            forecast_steps=8,
            forecast_interval_minutes=5,
            momentum_period=3,
            signal_strength_bars=16,
            drift_per_step=0.0012,
            horizon_label="next 40 minutes (4-hour window)",
            momentum_threshold=0.12,
            atr_sl_mult=1.5,
            atr_tp_mult=2.0,
        )
    if data_hours <= 8:
        return WindowParams(
            min_candles=10,
            forecast_steps=10,
            forecast_interval_minutes=5,
            momentum_period=4,
            signal_strength_bars=24,
            drift_per_step=0.0009,
            horizon_label="next 50 minutes",
            momentum_threshold=0.15,
            atr_sl_mult=1.75,
            atr_tp_mult=2.5,
        )
    return WindowParams(
        min_candles=10,
        forecast_steps=12,
        forecast_interval_minutes=5,
        momentum_period=5,
        signal_strength_bars=30,
        drift_per_step=0.0008,
        horizon_label="next 1 hour",
        momentum_threshold=0.2,
        atr_sl_mult=2.0,
        atr_tp_mult=3.0,
    )
