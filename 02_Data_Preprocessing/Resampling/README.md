# 🔄 Time Series Resampling

## Overview

Resampling changes the **temporal resolution** of your data.

| Type | Direction | Example |
|------|-----------|---------|
| **Downsampling** | Fine → Coarse | Hourly → Daily |
| **Upsampling** | Coarse → Fine | Monthly → Daily |
| **Frequency enforcement** | Irregular → Regular | Transaction data → Daily |

---

## Downsampling (Aggregation)

```python
# Hourly → Daily
daily = hourly.resample("D").mean()        # average
daily = hourly.resample("D").sum()         # total
daily = hourly.resample("D").last()        # end-of-period value

# Daily → Weekly (Mon start)
weekly = daily.resample("W-MON").sum()

# Daily → Monthly
monthly = daily.resample("MS").mean()

# Daily → Quarterly
quarterly = daily.resample("QS").sum()
```

---

## Upsampling (Interpolation)

```python
# Monthly → Daily (fill gaps with interpolation)
daily = monthly.resample("D").interpolate(method="linear")
daily = monthly.resample("D").interpolate(method="cubic")   # smoother
daily = monthly.resample("D").ffill()   # step-function (flat)
```

---

## Frequency Enforcement (Irregular → Regular)

```python
# Enforce daily frequency, filling gaps with NaN
regular = series.asfreq("D")   # or .resample("D").asfreq()

# Then handle NaN with your imputation strategy
regular = regular.interpolate(method="linear").ffill().bfill()
```

---

## Pandas Frequency Strings Reference

```
"D"       Daily
"B"       Business days only
"W"       Weekly (Sun)
"W-MON"   Weekly (Mon start)
"MS"      Month start
"ME"      Month end
"QS"      Quarter start
"QE"      Quarter end
"YS"      Year start
"H"       Hourly
"min"     Minutely
"S"       Secondly
```

---

## ⚠️ Resampling Pitfalls

| Pitfall | Problem | Fix |
|---------|---------|-----|
| Resampling before split | Aggregation uses future data | Resample within each fold |
| Wrong aggregation for target | Sum when mean is correct | Use domain knowledge |
| Upsampling creates fake precision | Interpolated values are estimates | Flag interpolated points |
| Timezone issues | Daylight saving creates 23/25-hour days | Convert to UTC first |
