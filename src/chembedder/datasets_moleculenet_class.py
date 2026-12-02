import os
import pandas as pd
from sklearn.model_selection import train_test_split
from rdkit import Chem


class DatasetLoader:
    def __init__(self):
        self.folder_path = "/home/david/modernbert_chemistry/fineweb/dataset/folder_data22"
        self.additional_path = "/home/david/modernbert_chemistry/fineweb/dataset/additional_smiles_based_moleculenet/classification"
        self.datasets_smiles = {}

    def _is_valid_smiles(self, smile):
        try:
            mol = Chem.MolFromSmiles(smile)
            return mol is not None
        except Exception:
            return False

    def load_csv_or_excel_folder(self):
        dataframes = {}
        for filename in os.listdir(self.folder_path):
            file_path = os.path.join(self.folder_path, filename)
            if os.path.isfile(file_path):
                if filename.lower().endswith(('.xlsx', '.xls', '.xlsm')):
                    df = pd.read_excel(file_path)
                elif filename.lower().endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    continue
                dataframes[filename] = df
        return dataframes

    def load_binary_classification_datasets(self):
        dfs = {}
        df = pd.read_csv(f"{self.folder_path}/Properties of Monomers.csv")
        dfs["E. Coh. (Monomer)"] = (df[["SMILES", "E_coh_bin"]], "E_coh_bin")
        dfs["Tg (Monomer)"] = (df[["SMILES", "T_g_bin"]], "T_g_bin")
        dfs["R_gyr (Monomer)"] = (df[["SMILES", "R_gyr_bin"]], "R_gyr_bin")
        dfs["Densities (Monomer)"] = (df[["SMILES", "Densities_bin"]], "Densities_bin")
        df = pd.read_excel(f"{self.folder_path}/Dynamic Viscosity.xlsx")
        df = df[df["viscosity_2bins_5050"].isin([0, 1])]
        dfs["Visc. Density"] = (df[["SMILES", "viscosity_2bins_5050"]], "viscosity_2bins_5050")
        df = pd.read_excel(f"{self.folder_path}/Melting Point of Molecules.xlsx")
        df["valid_smiles"] = df["SMILES"].apply(self._is_valid_smiles)
        df_clean = df[df["mp_bin"].isin([0, 1]) & df["valid_smiles"]].copy()
        dfs["Melting Temperature of Molecules"] = (df_clean[["SMILES", "mp_bin"]], "mp_bin")
        df = pd.read_csv("/data/david/benchmarks_classification/BBBP.csv")
        dfs["BBBP"] = (df[["smiles", "p_np"]].rename(columns={"smiles": "SMILES"}), "p_np")
        df = pd.read_csv("/data/david/benchmarks_classification/predictivity_binary_dataset_deepsa.csv")
        subset_df, _ = train_test_split(df, train_size=2000, stratify=df["labels"], random_state=42)
        dfs["Synthesability"] = (subset_df[["smiles", "labels"]].rename(columns={"smiles": "SMILES"}), "labels")
        df = pd.read_csv(f"{self.folder_path}/new_dataset22/Activation Energy of Cycloadditions.csv")
        dfs["Cycloadd. Energy"] = (df[["SMILES", "E_bin"]], "E_bin")
        df = pd.read_excel(f"{self.folder_path}/new_dataset22/Free Energy of Catalyzed Cleavage Reaction.xlsx")
        df["Smiles"] = df["Smiles"].str.strip("*")
        dfs["Free Energy Cleavage"] = (df.rename(columns={"Smiles": "SMILES"})[["SMILES", "deltaG4_realbin-27_-39"]], "deltaG4_realbin-27_-39")
        df = pd.read_csv(f"{self.additional_path}/BACE_moleculenet.csv")
        dfs["BACE"] = (df.rename(columns={"mol": "SMILES", "Class": "label"}), "label")
        df = pd.read_csv(f"{self.additional_path}/clintox.csv")
        dfs["Clintox FDA"] = (df[["smiles", "FDA_APPROVED"]].rename(columns={"smiles": "SMILES", "FDA_APPROVED": "label"}), "label")
        dfs["Clintox CT"] = (df[["smiles", "CT_TOX"]].rename(columns={"smiles": "SMILES", "CT_TOX": "label"}), "label")
        df = pd.read_csv(f"{self.additional_path}/HIV_moleculenet_dataset.csv").dropna()
        df0 = df[df["HIV_active"] == 0].sample(n=1443, random_state=42)
        df1 = df[df["HIV_active"] == 1].sample(n=1443, random_state=42)
        df_sample = pd.concat([df0, df1]).sample(frac=1, random_state=42)
        dfs["HIV"] = (df_sample[["smiles", "HIV_active"]].rename(columns={"smiles": "SMILES", "HIV_active": "label"}), "label")
        df = pd.read_csv(f"{self.additional_path}/sider.csv")
        for i, col in enumerate(df.columns):
            if col != "smiles":
                df_sub = df[["smiles", col]].copy()
                dfs[col] = (df_sub.rename(columns={"smiles": "SMILES", col: "label"}), "label")
        for name, (df_sub, label_col) in dfs.items():
            df_sub.rename(columns={label_col: "label"}, inplace=True)
            self.datasets_smiles[name] = (df_sub, "label")

        return self.datasets_smiles

    def list_dataset_names(self):
        return list(self.datasets_smiles.keys())

    def get_dataset(self, name):
        return self.datasets_smiles.get(name, None)

if __name__ == "__main__":
    loader = DatasetLoader()
    datasets = loader.load_binary_classification_datasets()
    print(f"\n✅ Loaded {len(datasets)} datasets:")
    for name, (df, _) in datasets.items():
        print(f"  • {name}: {df.shape}")
