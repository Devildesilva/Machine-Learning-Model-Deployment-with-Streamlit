import pandas as pd

# Public mirror of Titanic dataset (commonly used for teaching)
URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

if __name__ == "__main__":
    df = pd.read_csv(URL)
    df.to_csv("data/titanic.csv", index=False)
    print("Saved to data/titanic.csv")