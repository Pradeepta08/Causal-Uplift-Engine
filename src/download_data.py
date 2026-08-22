import os
import pandas as pd

def main():
    print("Fetching Hillstrom dataset from URL...")
    url = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
    
    # Read directly into pandas
    df = pd.read_csv(url)
    
    # Create directory if it doesn't exist
    os.makedirs("data/raw", exist_ok=True)
    
    # Save to CSV
    output_path = "data/raw/hillstrom_uplift.csv"
    df.to_csv(output_path, index=False)
    
    print(f"Dataset Shape: {df.shape}")
    print("\nFirst 3 rows:")
    print(df.head(3))

if __name__ == "__main__":
    main()
