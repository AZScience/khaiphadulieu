import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_massive_retail_data(num_rows=1000000):
    print(f"Generating a dataset for China Market ({num_rows:,} rows) for 2023-2026...")
    
    # 1. Setup massive pools
    customer_ids = [str(i) for i in range(10001, 30001)] # 20,000 unique customers
    
    # Diverse global markets - CHINA MAXIMIZED
    countries = (
        ['China'] * 90 + 
        ['USA'] * 3 + 
        ['France'] * 3 + 
        ['Japan'] * 4
    )
    
    # Generate 300 dummy products
    base_products = [
        ('WHITE HANGING HEART T-LIGHT HOLDER', 2.55), ('WHITE METAL LANTERN', 3.39), ('CREAM CUPID HEARTS COAT HANGER', 2.75), 
        ('KNITTED UNION FLAG HOT WATER BOTTLE', 3.75), ('RED WOOLLY HOTTIE WHITE HEART.', 3.39), ('SET 7 BABUSHKA NESTING BOXES', 8.50), 
        ('GLASS STAR FROSTED T-LIGHT HOLDER', 4.25), ('HAND WARMER UNION JACK', 1.85), ('HAND WARMER RED POLKA DOT', 1.85), 
        ('VICTORIAN GLASS HANGING T-LIGHT', 1.25), ('PAPER CHAIN KIT 50\'S CHRISTMAS', 2.95), ('REGENCY CAKESTAND 3 TIER', 12.75), 
        ('JUMBO BAG RED RETROSPOT', 2.08), ('CHARLOTTE BAG APPLES DESIGN', 0.85), ('JUMBO STORAGE BAG SUKI', 2.08), 
        ('PLASTERS IN TIN WOODLAND ANIMALS', 1.65), ('LUNCH BAG RED RETROSPOT', 1.65), ('LUNCH BAG SUKI DESIGN', 1.65), 
        ('LUNCH BAG  BLACK SKULL.', 1.65), ('LUNCH BAG SPACEBOY DESIGN', 1.65), ('RECORD FRAME 7" SINGLE SIZE', 2.55), 
        ('SET/10 BLUE POLKADOT PARTY CANDLES', 1.25), ('SET 6 SCHOOL MILK BOTTLES IN CRATE', 3.75), ('ALPHABET STENCIL CRAFT', 1.25), 
        ('FELTCRAFT SANTA BAUBLE', 1.25), ('DOORMAT KEEP CALM AND CARRY ON', 7.95), ('FELTCRAFT PRINCESS LOLA DOLL', 3.75), 
        ('VINTAGE SNAP CARDS', 0.85), ('SET OF 3 CAKE TINS PANTRY DESIGN', 4.95), ('VINTAGE DOILY DELUXE SEWING KIT', 5.95)
    ]
    
    products = []
    # Create 300 products 
    for i in range(300):
        base = base_products[i % len(base_products)]
        prefix_code = 10000 + i
        variation = [" (LARGE)", " (SMALL)", " (RED)", " (BLUE)", " (VINTAGE)", " (PREMIUM)", " (BASIC)", ""]
        products.append((str(prefix_code), base[0] + random.choice(variation), round(base[1] * random.uniform(0.5, 4.0), 2)))
        
    data = []
    start_date = datetime(2023, 1, 1)
    total_days = (datetime(2026, 4, 10) - start_date).days # From Jan 2023 to April 2026
    
    # 2. Generate rows
    for i in range(num_rows):
        invoice_no = str(600000 + (i // 15)) # Each invoice has ~15 items
        product = random.choice(products)
        customer_id = random.choice(customer_ids)
        
        # Distribute over 2023-2026
        random_days = random.randint(0, total_days)
        
        # Inject seasonal peaks (November/December)
        day_of_year = random_days % 365
        if random.random() < 0.25 and day_of_year > 300: 
            random_days = random.randint(300, 365) + 365 * (random_days // 365)
             
        invoice_date = start_date + timedelta(days=random_days, hours=random.randint(6, 23)) 
        
        # Quantity logic
        if random.random() < 0.02:
            quantity = random.randint(100, 1000) # Whales
        else:
            quantity = random.randint(1, 25)
            
        # Cancellations
        if random.random() < 0.05: # 5% return rate
            quantity = -random.randint(1, 5)
            invoice_no = 'C' + invoice_no
            
        data.append({
            'InvoiceNo': invoice_no,
            'StockCode': product[0],
            'Description': product[1],
            'Quantity': quantity,
            'InvoiceDate': invoice_date.strftime('%Y-%m-%d %H:%M:%S'),
            'UnitPrice': product[2],
            'CustomerID': customer_id,
            'Country': random.choice(countries)
        })
        
        if (i+1) % 200000 == 0:
            print(f"Generated {i+1} rows...")
    
    print("Writing to DataFrame (this might take a moment)...")
    df = pd.DataFrame(data)
    
    # Sort by date
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df = df.sort_values(by='InvoiceDate').reset_index(drop=True)
    
    filename = 'data.csv'
    print(f"Saving to {filename}...")
    df.to_csv(filename, index=False)
    print(f"DONE! Successfully created {filename} with 1,000,000 rows.")

if __name__ == "__main__":
    generate_massive_retail_data(1000000)
