import os
import pandas as pd
from typing import Dict


class DatasetLoader:
    def __init__(self, main_folder: str, sub_folder: str = None):
        self.main_folder = main_folder
        self.sub_folder = sub_folder
        self.dataframes: Dict[str, pd.DataFrame] = {}

    def _load_file(self, file_path: str) -> pd.DataFrame:
        if file_path.endswith((".xlsx", ".xls", ".xlsm")):
            return pd.read_excel(file_path)
        elif file_path.endswith(".csv"):
            return pd.read_csv(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

    def load_all(self):
        folders = [self.main_folder]
        if self.sub_folder:
            folders.append(self.sub_folder)

        for folder in folders:
            for filename in os.listdir(folder):
                file_path = os.path.join(folder, filename)
                if os.path.isfile(file_path) and any(filename.endswith(ext) for ext in ['.csv', '.xlsx', '.xls', '.xlsm']):
                    try:
                        df = self._load_file(file_path)
                        self.dataframes[filename] = df
                    except Exception as e:
                        print(f"⚠️ Failed to load {filename}: {e}")
        return self.dataframes


class DatasetBuilder:
    def __init__(self):
        self.datasets: Dict[str, pd.DataFrame] = {}

    def add_dataset(self, name: str, df: pd.DataFrame, input_col: str, label_col: str):
        if input_col not in df.columns or label_col not in df.columns:
            print(f"❌ Skipping {name}: missing '{input_col}' or '{label_col}'")
            return
        df_clean = df[[input_col, label_col]].copy().dropna()
        df_clean.columns = ["text", "label"]
        self.datasets[name] = df_clean

    def get_datasets(self) -> Dict[str, pd.DataFrame]:
        return self.datasets

    def get_summary(self) -> pd.DataFrame:
        return pd.DataFrame.from_dict({name: df.columns.tolist() for name, df in self.datasets.items()}, orient="index")


def load_and_prepare_datasets() -> Dict[str, pd.DataFrame]:
    main_folder = "/home/david/modernbert_chemistry/fineweb/dataset/folder_data22"
    sub_folder = "/home/david/modernbert_chemistry/fineweb/dataset/folder_data22/new_dataset22"

    loader = DatasetLoader(main_folder, sub_folder)
    raw_data = loader.load_all()

    builder = DatasetBuilder()

    dataset_specs = {
        "Prop. Mg Alloy": ("Microstructural Properties of Magnesium Alloys.xlsx", "Materials", "grain_size"),
        "Gasification Biomass": ("Gasification of Biomass.xlsx", "name_all_prop", "H2_CO"),
        "Carbondioxide Adsorption": ("Carbondioxide Adsorption of Biomass-derived Adsorbents CO2ads.xlsx", "adsorption_all_inputs", "CO2 ads (mmol/g)"),
        "Carbondioxide Adsorption Biomass derived": ("Carbondioxide Adsorption of Biomass-derived Adsorbents.xlsx", "synthesis", "BET (m2/g)"),
        "Pore Volume matiral Carbondioxide Adsorption": ("Carbondioxide Adsorption of Biomass-derived Adsorbents.xlsx", "synthesis", "Pore volume (cm3/g)"),
        "Free Energy of cat. cleavage react.": ("Free Energy of Catalyzed Cleavage Reaction.xlsx", "Name", "ΔG4"),
        "H2 Storage Cap. Heat Formation": ("Hydrogen Storage Capacity of Metal Hydrides.csv", "Composition_Formula", "Heat_of_Formation_kJperMolH2"),
        "H2 Storage Cap. LN pressure": ("Hydrogen Storage Capacity of Metal Hydrides.csv", "Composition_Formula", "ln_pressure"),
        "MOFs LCD (Å)": ("Gas Uptake and Diffusion of MOFs.csv", "MOF", "LCD (Å)"),
        "MOFs PLD (Å)": ("Gas Uptake and Diffusion of MOFs.csv", "MOF", "PLD (Å)"),
        "MOFs density (g/cm3)": ("Gas Uptake and Diffusion of MOFs.csv", "MOF", "density (g/cm3)"),
        "MOFs Porosity": ("Gas Uptake and Diffusion of MOFs.csv", "MOF", "Porosity"),
        "MOFs Pore Volume (cm3/g)": ("Gas Uptake and Diffusion of MOFs.csv", "MOF", "Pore Volume (cm3/g)"),
        "Thermal Desalination GOR": ("Thermal Desalination of Water.csv", "effects_T", "GOR"),
        "Thermal Desalination Specific Surface": ("Thermal Desalination of Water.csv", "effects_T", "specific_surface"),
        "Thermal Desalination Delta T": ("Thermal Desalination of Water.csv", "effects_T", "delta_T"),
        "Thermal Desalination Steam Pressure": ("Thermal Desalination of Water.csv", "effects_T", "steam_pressure"),
        "Stability Gas Sensors": ("Stability of Gas Sensors.xlsx", "synthesis", "diff_5_15day"),
        "Stability Gas Sensors_particle_sizes_aged": ("Stability of Gas Sensors.xlsx", "synthesis", "particle_size_aged"),
        "Stability Gas Sensors_particle_sizes_fresh": ("Stability of Gas Sensors.xlsx", "synthesis", "particle_size_fresh"),
        "Stability Gas Sensors BET": ("Stability of Gas Sensors.xlsx", "synthesis", "BET_fresh"),
    }

    for name, (filename, input_col, label_col) in dataset_specs.items():
        df = raw_data.get(filename)
        if df is not None:
            builder.add_dataset(name, df, input_col, label_col)
        else:
            print(f"⚠️ File not found in loaded data: {filename}")

    return builder.get_datasets()


if __name__ == "__main__":
    datasets = load_and_prepare_datasets()
    print("✅ Prepared datasets:")
    for name, df in datasets.items():
        print(f"{name}: {df.shape[0]} rows, {df.columns.tolist()}")
