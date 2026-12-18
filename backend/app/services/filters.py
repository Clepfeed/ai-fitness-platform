import pandas as pd

class SafetyFilter:
    def __init__(self, df, injury_mapping: dict):
        self.df = df
        self.injury_mapping = injury_mapping 

    def filter_data(self, user_equipment, user_injuries):
        df_safe = self.df.copy()
        if not user_equipment:
            user_equipment = ['Body Only']
            
        valid_equip = set(user_equipment) | {'Body Only'}
        df_safe = df_safe[df_safe['Equipment'].isin(valid_equip)]

        for injury in user_injuries:
            if injury in self.injury_mapping:
                col_name = self.injury_mapping[injury]
                if col_name in df_safe.columns:
                    df_safe = df_safe[df_safe[col_name] == 0]
        return df_safe