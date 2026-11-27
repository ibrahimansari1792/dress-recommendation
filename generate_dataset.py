"""
generate_dataset.py

Generates a synthetic, but realistic and diverse, ladies' dress product
dataset for the Ladies' Dress Recommendation System project.

IMPORTANT: This is a SYNTHETIC / DEMONSTRATION dataset generated
programmatically for educational purposes. It does NOT represent real
customer data or a real product catalog.

Run:
    python generate_dataset.py

Output:
    ladies_dresses.csv  (in the same folder)
"""

import random
import csv
import os

random.seed(42)

CATEGORIES = ["Kurti", "Saree", "Dress", "Top", "Skirt", "Jeans",
              "Palazzo", "Salwar Suit", "Lehenga", "Gown", "Co-ord Set", "Jumpsuit"]

# Dress types mapped loosely to categories (kept flexible / can overlap)
DRESS_TYPES_BY_CATEGORY = {
    "Kurti": ["Anarkali", "A-Line", "Straight Cut", "High-Low", "Angrakha"],
    "Saree": ["Silk Saree", "Cotton Saree", "Georgette Saree", "Chiffon Saree", "Banarasi Saree"],
    "Dress": ["Bodycon", "A-Line Dress", "Maxi Dress", "Shift Dress", "Wrap Dress"],
    "Top": ["Crop Top", "Tunic", "Peplum Top", "Off-Shoulder Top", "Blouse"],
    "Skirt": ["A-Line Skirt", "Pencil Skirt", "Pleated Skirt", "Wrap Skirt"],
    "Jeans": ["Skinny Fit", "Bootcut", "Straight Fit", "Mom Fit", "Flared"],
    "Palazzo": ["Printed Palazzo", "Solid Palazzo", "Culottes"],
    "Salwar Suit": ["Anarkali Suit", "Patiala Suit", "Straight Suit", "Sharara Suit"],
    "Lehenga": ["Bridal Lehenga", "Party Lehenga", "A-Line Lehenga", "Circular Lehenga"],
    "Gown": ["Evening Gown", "Ball Gown", "Fit and Flare Gown", "Mermaid Gown"],
    "Co-ord Set": ["Two-Piece Set", "Three-Piece Set", "Shirt-Skirt Set"],
    "Jumpsuit": ["Wide Leg Jumpsuit", "Fitted Jumpsuit", "Culotte Jumpsuit"],
}

COLORS = ["Black", "White", "Red", "Blue", "Green", "Yellow", "Pink",
          "Maroon", "Beige", "Grey", "Navy", "Orange", "Purple", "Mustard", "Teal"]

FABRICS = ["Cotton", "Silk", "Georgette", "Chiffon", "Rayon", "Linen",
           "Denim", "Velvet", "Net", "Crepe", "Satin", "Polyester"]

SIZES_POOL = ["XS", "S", "M", "L", "XL", "XXL"]

OCCASIONS = ["Casual", "Formal", "Party", "Wedding", "Festive", "Office", "Traditional", "Vacation"]

SEASONS = ["Summer", "Winter", "Monsoon", "All Season"]

STYLES = ["Traditional", "Western", "Indo-Western", "Bohemian", "Minimalist", "Contemporary"]

BRANDS = ["Aaranya", "Vastraa", "Chic Threads", "Nirvana Fashion", "Urban Weave",
          "Lotus Couture", "Meraki Styles", "Rangrez", "Saffron Studio", "Zara Bloom"]


def price_for(category, fabric, style):
    """Generate a semi-realistic price depending on category/fabric/style."""
    base = {
        "Kurti": 700, "Saree": 1500, "Dress": 1200, "Top": 500, "Skirt": 600,
        "Jeans": 900, "Palazzo": 500, "Salwar Suit": 1300, "Lehenga": 4000,
        "Gown": 3000, "Co-ord Set": 1400, "Jumpsuit": 1300
    }[category]

    fabric_multiplier = {
        "Cotton": 1.0, "Silk": 1.8, "Georgette": 1.3, "Chiffon": 1.3,
        "Rayon": 1.0, "Linen": 1.2, "Denim": 1.1, "Velvet": 1.7,
        "Net": 1.4, "Crepe": 1.2, "Satin": 1.4, "Polyester": 0.9
    }[fabric]

    style_multiplier = {
        "Traditional": 1.2, "Western": 1.0, "Indo-Western": 1.15,
        "Bohemian": 1.05, "Minimalist": 0.95, "Contemporary": 1.05
    }[style]

    price = base * fabric_multiplier * style_multiplier
    price *= random.uniform(0.85, 1.35)
    return round(price / 10) * 10  # round to nearest 10


def sizes_available():
    """Return a realistic subset of sizes a product is available in."""
    k = random.choice([3, 4, 5, 6])
    return sorted(set(random.sample(SIZES_POOL, k)), key=SIZES_POOL.index)


def generate_records(n=420):
    records = []
    for i in range(1, n + 1):
        category = random.choice(CATEGORIES)
        dress_type = random.choice(DRESS_TYPES_BY_CATEGORY[category])
        color = random.choice(COLORS)
        fabric = random.choice(FABRICS)
        occasion = random.choice(OCCASIONS)
        season = random.choice(SEASONS)
        style = random.choice(STYLES)
        brand = random.choice(BRANDS)
        avail_sizes = sizes_available()
        price = price_for(category, fabric, style)
        rating = round(random.uniform(2.8, 5.0), 1)

        product_name = f"{brand} {color} {fabric} {dress_type}"

        # Occasional intentional messiness (to be handled by preprocessing.py)
        # ~3% missing rating, ~2% missing fabric, a few duplicate rows, a couple invalid values
        if random.random() < 0.03:
            rating = ""
        if random.random() < 0.02:
            fabric = ""

        records.append({
            "Product_ID": f"P{i:04d}",
            "Product_Name": product_name,
            "Category": category,
            "Dress_Type": dress_type,
            "Color": color,
            "Fabric": fabric,
            "Size": ",".join(avail_sizes),
            "Occasion": occasion,
            "Season": season,
            "Style": style,
            "Price": price,
            "Rating": rating,
            "Brand": brand,
        })

    # Inject a handful of duplicate rows (to be cleaned in preprocessing)
    for _ in range(6):
        records.append(dict(random.choice(records)))

    # Inject a couple of invalid rows (to be handled/cleaned)
    if len(records) > 5:
        bad1 = dict(records[10]); bad1["Product_ID"] = "P9001"; bad1["Price"] = -500
        bad2 = dict(records[20]); bad2["Product_ID"] = "P9002"; bad2["Rating"] = 7.5
        bad3 = dict(records[30]); bad3["Product_ID"] = "P9003"; bad3["Category"] = ""
        records.extend([bad1, bad2, bad3])

    random.shuffle(records)
    return records


def main():
    records = generate_records(420)
    out_path = os.path.join(os.path.dirname(__file__), "ladies_dresses.csv")
    fieldnames = ["Product_ID", "Product_Name", "Category", "Dress_Type", "Color",
                  "Fabric", "Size", "Occasion", "Season", "Style", "Price", "Rating", "Brand"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    print(f"Generated {len(records)} records -> {out_path}")


if __name__ == "__main__":
    main()
