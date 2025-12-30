import os
import glob
import duckdb
from typing import List, Dict, Tuple
from pandas import DataFrame, Timestamp
from datetime import datetime
import pandas as pd
import tqdm

class UCSF_ICD_DataReader:
    def __init__(self, parquet_folder_full_path: str, parquet_file_name_pattern: str):
        self.parquet_folder_full_path = parquet_folder_full_path
        self.parquet_file_name_pattern = parquet_file_name_pattern
        self.__patient_id_column_name = "IP_PATIENT_ID"
        self.__diagnosis_date_column_name = "DIAGNOSIS_DATE"
        self.__ICD_10_column_name_pattern = "ICD10_*"
        self.load_saved_train_sequence_name = os.path.join(parquet_folder_full_path, "ucsf_icd10_train_sequences.pkl")
        self.load_saved_validation_sequence_name = os.path.join(parquet_folder_full_path,"ucsf_icd10_validation_sequences.pkl")
        self.load_saved_test_sequence_name = os.path.join(parquet_folder_full_path, "ucsf_icd10_test_sequences.pkl")
        self.parquet_file_full_paths = self.__get_parquet_files_list(
            parquet_folder_full_path, parquet_file_name_pattern
        )
        # The last file is reserved for testing, and the last but one file is reserved for validation. The rest are for training.
        self.train_parquet_file_full_paths = self.parquet_file_full_paths[:-2]
        self.validation_parquet_file_full_paths = [self.parquet_file_full_paths[-2]]
        self.test_parquet_file_full_paths = [self.parquet_file_full_paths[-1]]

    def __get_parquet_files_list(self, parquet_folder_full_path: str, parquet_file_name_pattern: str):
        parquet_file_full_paths = glob.glob(
            os.path.join(parquet_folder_full_path, parquet_file_name_pattern)
        )
        parquet_file_full_paths.sort()
        return parquet_file_full_paths
    
    def get_number_of_patients_in_files_list(self, parquet_file_full_paths: list):
        query = f"""
        SELECT COUNT(DISTINCT IP_PATIENT_ID) AS num_patients 
        FROM read_parquet({parquet_file_full_paths})
        """
        result = duckdb.query(query).to_df()
        return result['num_patients'][0]
    
    def get_average_num_encounters_per_patient_in_files_list(self, parquet_file_full_paths: list):
        query = f"""
        SELECT AVG(encounter_count) AS avg_num_encounters_per_patient
        FROM (
            SELECT IP_PATIENT_ID, COUNT(*) AS encounter_count
            FROM read_parquet({parquet_file_full_paths})
            GROUP BY IP_PATIENT_ID
        )
        """
        result = duckdb.query(query).to_df()
        return result['avg_num_encounters_per_patient'][0]
    
    def transform_all_patients_encounters_to_sequences(self, parquet_file_full_paths: list, post_processing=True, limit_num_entires=None, load_saved=False, load_saved_set_name=None) -> Dict[str, List[Tuple[datetime, str]]]:
        """If load_saved is True, it will try to load the saved sequences from a pickle file instead of reading from the Parquet files. In this case, load_saved_set_name should be one of 'train', 'validation', or 'test' to determine which saved file to load."""
        query = f"""
        SELECT {self.__patient_id_column_name}, {self.__diagnosis_date_column_name}, columns('{self.__ICD_10_column_name_pattern}')
        FROM read_parquet({parquet_file_full_paths})
        ORDER BY {self.__patient_id_column_name}, {self.__diagnosis_date_column_name}
        """
        if limit_num_entires is not None:
            query += f" LIMIT {limit_num_entires}"
        if load_saved_set_name == 'train':
            saved_file_name = self.load_saved_train_sequence_name
        elif load_saved_set_name == 'validation':
            saved_file_name = self.load_saved_validation_sequence_name
        elif load_saved_set_name == 'test':
            saved_file_name = self.load_saved_test_sequence_name
        else:
            saved_file_name = None
        if load_saved:
            if saved_file_name is not None and os.path.exists(saved_file_name):
                print(f"Loading saved patient ICD-10 sequences from {saved_file_name}...")
                patient_id_to_sequences = pd.read_pickle(saved_file_name)
                return patient_id_to_sequences

        encounters_df = duckdb.query(query).to_df()
        patient_id_to_sequences = {}
        current_patient_id = None
        current_patient_encounters = []
        for index, row in tqdm.tqdm(encounters_df.iterrows(), total=len(encounters_df)):
            patient_id = row[self.__patient_id_column_name]
            if current_patient_id is None:
                current_patient_id = patient_id
            if patient_id != current_patient_id:
                # Process the previous patient's encounters
                sequence = self.transform_encounters_to_sequence_format(
                    pd.DataFrame(current_patient_encounters), post_processing=post_processing
                )
                patient_id_to_sequences[current_patient_id] = sequence
                # Reset for the new patient
                current_patient_id = patient_id
                current_patient_encounters = []
            current_patient_encounters.append(row)
        # Process the last patient's encounters
        if current_patient_id is not None and len(current_patient_encounters) > 0:
            sequence = self.transform_encounters_to_sequence_format(
                pd.DataFrame(current_patient_encounters), post_processing=post_processing
            )
            patient_id_to_sequences[current_patient_id] = sequence
        # Save the sequences to a pickle file for future use
        if saved_file_name is not None:
            print(f"Saving patient ICD-10 sequences to {saved_file_name}...")
            # Save to pickle
            import pickle
            with open(saved_file_name, 'wb') as f:
                pickle.dump(patient_id_to_sequences, f)
        return patient_id_to_sequences
    
    def get_encounters_for_patient_id(self, parquet_file_full_paths: list, patient_id: str) -> DataFrame:
        query = f"""
        SELECT {self.__patient_id_column_name}, {self.__diagnosis_date_column_name}, columns('{self.__ICD_10_column_name_pattern}')
        FROM read_parquet({parquet_file_full_paths})
        WHERE IP_PATIENT_ID = '{patient_id}'
        ORDER BY DIAGNOSIS_DATE
        """
        result = duckdb.query(query).to_df()
        return result
    
    def transform_encounters_to_sequence_format(self, encounters_df, post_processing=True) -> List[Tuple[datetime, str]]:
        # The sequence is a tuple of (diagnosis_date, ICD10_code). This means that if a patient has multiple ICD10 codes on the same date, we will have multiple entries for that date.
        # If post_processing is True, we will repeat the ICD10 codes that appeared on the previous encounter date in the next encounter date if they do not appear on that date.
        sequence = []
        for index, row in encounters_df.iterrows():
            diagnosis_date: Timestamp = row[self.__diagnosis_date_column_name]
            # Convert Timestamp to date only (remove time part)
            diagnosis_date: datetime = diagnosis_date.date()
            for icd10_code in encounters_df.columns:
                if icd10_code.startswith("ICD10_"):
                    icd10_code_value = row[icd10_code]
                    if icd10_code_value is not None and icd10_code_value != 0:
                        sequence.append((diagnosis_date, icd10_code))
        if post_processing:
            # Post-processing to repeat ICD10 codes from previous encounter date if they do not appear on the current date
            processed_sequence = []
            last_icd10_codes = set()
            last_diagnosis_date = None
            for diagnosis_date, icd10_code in sequence:
                if last_diagnosis_date is not None and diagnosis_date != last_diagnosis_date:
                    # Add missing ICD10 codes from the last encounter date
                    for code in last_icd10_codes:
                        if (last_diagnosis_date, code) not in processed_sequence:
                            processed_sequence.append((last_diagnosis_date, code))
                processed_sequence.append((diagnosis_date, icd10_code))
                last_icd10_codes.add(icd10_code)
                last_diagnosis_date = diagnosis_date
            # AB: If the following code is commented so that we do not repeat the last encounter's ICD10 codes again at the end of the sequence. As the final sequence is considered as the LLM labels to predict.
            # Add remaining ICD10 codes from the last encounter date
            for code in last_icd10_codes:
                if (last_diagnosis_date, code) not in processed_sequence:
                    processed_sequence.append((last_diagnosis_date, code))
            sequence = processed_sequence
        return sequence
    
    def split_all_patients_sequences_into_input_and_label(self, patient_id_to_sequences: Dict[str, List[Tuple[datetime, str]]], label_encounter_idx=-1) -> Tuple[Dict[str, List[Tuple[datetime, str]]], Dict[str, List[Tuple[datetime, str]]]]:
        patient_id_to_input_sequences = {}
        patient_id_to_label_sequences = {}
        for patient_id, sequence in patient_id_to_sequences.items():
            input_sequence, label_sequence = self.split_sequence_into_input_and_label(sequence, label_encounter_idx=label_encounter_idx)
            if len(input_sequence) == 0 or len(label_sequence) == 0:
                continue # Skip patients with empty input or label sequences
            patient_id_to_input_sequences[patient_id] = input_sequence
            patient_id_to_label_sequences[patient_id] = label_sequence
        return patient_id_to_input_sequences, patient_id_to_label_sequences
    
    @staticmethod
    def split_sequence_into_input_and_label(sequence: list, label_encounter_idx=-1) -> Tuple[List[Tuple[datetime, str]], List[Tuple[datetime, str]]]:
        """This function splits the sequence into input and label strings for the LLM prompt."""
        # All the encounters until the label_encounter_idx (not inclusive) are considered as input. label_encounter_idx default value is -1, which means the last encounter is the label. If the label encounter index is -2, then the last encounter is not included in both the input and the label.
        # Find the index of the encounter to split the sequence
        encounter_dates = []
        for diagnosis_date, icd10_code in sequence:
            if diagnosis_date not in encounter_dates:
                encounter_dates.append(diagnosis_date)
        if label_encounter_idx < -len(encounter_dates) or label_encounter_idx >= len(encounter_dates):
            raise ValueError(f"label_encounter_idx {label_encounter_idx} is out of range for the sequence with {len(encounter_dates)} encounters.")
        split_encounter_date = encounter_dates[label_encounter_idx]
        input_sequence = []
        label_sequence = []
        for diagnosis_date, icd10_code in sequence:
            if diagnosis_date < split_encounter_date:
                input_sequence.append((diagnosis_date, icd10_code))
            elif diagnosis_date == split_encounter_date:
                label_sequence.append((diagnosis_date, icd10_code))
        return input_sequence, label_sequence
        
    
    def print_patient_encounter_sequence(self, sequence: list, patient_id: str):
        """This function takes the output of transform_encounters_to_sequence_format and prints it in a readable format."""
        print(f"Patient ID: {patient_id}")
        for diagnosis_date, icd10_code in sequence:
            print(f"\tDate: {diagnosis_date}, ICD-10 Code: {icd10_code}")
    
    def get_num_unique_icd10_codes(self, parquet_file_full_paths: list):
        # Convert "ICD10_*" -> "ICD10_%"
        like_pattern = self.__ICD_10_column_name_pattern.replace("*", "%")

        query = f"""
        SELECT COUNT(*) AS icd10_column_count
        FROM (
            DESCRIBE SELECT * FROM read_parquet({parquet_file_full_paths})
        ) d
        WHERE d.column_name ILIKE '{like_pattern}'
        """
        return duckdb.query(query).fetchone()[0]
    
    def get_unique_values_inside_all_icd10_columns(self, parquet_file_full_paths: list):
        import tqdm
        # Get all ICD-10 column names
        like_pattern = self.__ICD_10_column_name_pattern.replace("*", "%")
        query_get_columns = f"""
        SELECT d.column_name
        FROM (
            DESCRIBE SELECT * FROM read_parquet({parquet_file_full_paths})
        ) d
        WHERE d.column_name ILIKE '{like_pattern}'
        """
        icd10_columns_df = duckdb.query(query_get_columns).to_df()
        icd10_column_names = icd10_columns_df['column_name'].tolist()

        unique_icd10_values = set()
        icd10_code_to_unique_values = {}
        for col_name in tqdm.tqdm(icd10_column_names):
            query_get_unique_values = f"""
            SELECT DISTINCT {col_name} AS icd10_code
            FROM read_parquet({parquet_file_full_paths})
            """
            col_values_df = duckdb.query(query_get_unique_values).to_df()
            col_values_set = set(col_values_df['icd10_code'].tolist())
            unique_icd10_values.update(col_values_set)
            icd10_code_to_unique_values[col_name] = col_values_set
        return unique_icd10_values, icd10_code_to_unique_values

    

def read_paraquet_file(file_path):
    patient_id_column_name = "IP_PATIENT_ID"
    diagnosis_date_column_name = "DIAGNOSIS_DATE"
    ICD_10_column_name_pattern = "ICD10_*"
    # Construct the SQL query to read the required columns from the Parquet file
    query = f"""
    SELECT {patient_id_column_name}, {diagnosis_date_column_name}, columns('{ICD_10_column_name_pattern}')
    FROM read_parquet('{file_path}')
    where ICD10_A04 = 2
    LIMIT 5
    """
    df = duckdb.query(query).to_df()

    # print(df)
    return df


if __name__ == "__main__":
    file_path = "data/combined_sequence_1_to_100_with_all_icds.parquet"

    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, file_path)
    df = read_paraquet_file(file_path)
    print(df.head())

    ucsf_ICD_reader = UCSF_ICD_DataReader(
        parquet_folder_full_path="data",
        parquet_file_name_pattern="combined_sequence_*.parquet"
    )
    print(ucsf_ICD_reader.parquet_file_full_paths)

    num_patients = ucsf_ICD_reader.get_number_of_patients_in_files_list(
        ucsf_ICD_reader.parquet_file_full_paths
    )
    print(f"Number of training patients: {num_patients:,}")

    avg_num_encounters_per_patient = ucsf_ICD_reader.get_average_num_encounters_per_patient_in_files_list(
        ucsf_ICD_reader.parquet_file_full_paths
    )
    print(f"Average number of encounters per patient: {avg_num_encounters_per_patient:.2f}")

    num_unique_icd10_codes = ucsf_ICD_reader.get_num_unique_icd10_codes(
        ucsf_ICD_reader.parquet_file_full_paths
    )
    print(f"Number of unique ICD-10 codes: {num_unique_icd10_codes:,}")

    # unique_icd10_codes_values, icd10_code_to_unique_values = ucsf_ICD_reader.get_unique_values_inside_all_icd10_columns(
    #     ucsf_ICD_reader.parquet_file_full_paths
    # )
    # with open('icd10_unique_values.txt', 'w') as f:
    #     for icd10_col, unique_values in icd10_code_to_unique_values.items():
    #         f.write(f"ICD-10 Column: {icd10_col}, Unique Values: {unique_values}\n")
    # print(f"Number of unique ICD-10 code values across all ICD-10 columns: {len(unique_icd10_codes_values):,}")

    patient_id_to_check = 'D0012AA359CFEB'
    patient_encounters_df = ucsf_ICD_reader.get_encounters_for_patient_id(
        ucsf_ICD_reader.parquet_file_full_paths, patient_id_to_check
    )
    print(patient_encounters_df)
    print("Without Post-Processing:")
    icd10_sequence_list = ucsf_ICD_reader.transform_encounters_to_sequence_format(patient_encounters_df, post_processing=False)
    ucsf_ICD_reader.print_patient_encounter_sequence(icd10_sequence_list, patient_id_to_check)
    print("With Post-Processing:")
    icd10_sequence_list = ucsf_ICD_reader.transform_encounters_to_sequence_format(patient_encounters_df, post_processing=True)
    ucsf_ICD_reader.print_patient_encounter_sequence(icd10_sequence_list, patient_id_to_check)
    input_sequence, label_sequence = ucsf_ICD_reader.split_sequence_into_input_and_label(icd10_sequence_list, label_encounter_idx=-1)
    print("Input Sequence:")
    ucsf_ICD_reader.print_patient_encounter_sequence(input_sequence, patient_id_to_check)
    print("Label Sequence:")
    ucsf_ICD_reader.print_patient_encounter_sequence(label_sequence, patient_id_to_check)
