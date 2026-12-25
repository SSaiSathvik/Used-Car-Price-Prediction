"""Optional refresh from rdatasets 0.2.10. The CSV is already bundled."""
from pathlib import Path
from rdatasets import data

df = data("modeldata", "car_prices")
makes = ["Buick", "Cadillac", "Chevy", "Pontiac", "Saab", "Saturn"]
bodies = ["convertible", "coupe", "hatchback", "sedan", "wagon"]
for name, columns in [("make", makes), ("body", bodies)]:
    assert df[columns].sum(axis=1).eq(1).all()
    df[name] = df[columns].idxmax(axis=1)
df = df.drop(columns=makes + bodies).rename(columns={"rownames": "id"})
df.columns = df.columns.str.lower()
df.to_csv(Path(__file__).parent / "data/cars.csv", index=False, float_format="%.2f")
