import numpy as np
import pandas as pd

RAW = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats']

def parse_cars(frame):
    result = frame.copy()
    number = r"^\s*(\d+(?:\.\d+)?)"
    for col in ["mileage", "engine", "max_power"]:
        values = result[col].astype("string").str.extract(number, expand=False)
        result[col] = pd.to_numeric(values, errors="coerce").astype(float)

    text = result["torque"].astype("string").str.lower().str.replace(",", "", regex=False)
    moment = pd.to_numeric(text.str.extract(number, expand=False), errors="coerce").astype(float)
    kgm = text.str.contains("kgm", na=False) & ~text.str.contains(r"^\s*[\d.]+\s*nm", na=False)
    result["torque"] = moment.where(~(kgm & moment.lt(60)), moment * 9.80665)

    rpm = text.str.extract(r"(?:@|\bat\b|/)\s*(\d{3,5})(?:\s*[-–~]\s*(\d{3,5}))?")
    upper = pd.to_numeric(rpm[1].fillna(rpm[0]), errors="coerce").astype(float)
    result["max_torque_rpm"] = upper.where(upper.between(500, 10000))

    for col in ["year", "km_driven", "seats"]:
        result[col] = pd.to_numeric(result[col], errors="coerce").astype(float)
    return result

def name_words(names):
    names = names.astype("string").str.casefold()
    return names.str.replace(r"^land\s+rover\b", "land_rover", regex=True).str.split()

def brand_features(parsed):
    result = parsed[RAW + ["max_torque_rpm"]].copy()

    for col in ["fuel", "seller_type", "transmission", "owner"]:
        values = result[col].astype("string").str.strip()
        result[col] = values.astype(object).where(values.notna() & values.ne(""), np.nan)

    brand = name_words(result["name"]).str[0]
    result["name"] = brand.astype(object).where(brand.notna(), np.nan)
    return result

def rich_features(parsed):
    result = brand_features(parsed)
    family = name_words(parsed["name"]).str[:2].str.join(" ")
    result["family"] = family.astype(object).where(family.notna(), np.nan)

    year = result["year"] - 2000
    power = result["max_power"]
    engine_l = result["engine"].where(result["engine"].gt(0)) / 1000
    result["year_sq"] = year ** 2
    result["power_sq"] = power ** 2
    result["power_per_liter"] = power / engine_l
    result["year_power"] = year * power
    result["log_km"] = np.log1p(result["km_driven"].where(result["km_driven"].ge(0)))
    result["specs_missing"] = result[
        ["engine", "mileage", "max_power", "torque", "max_torque_rpm"]
    ].isna().sum(axis=1)
    return result
