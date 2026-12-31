"""Take Label Studio strong labels and create a formatted dataset.

Usage:

    python3 from_labelstudio -exported_labels /path/.json -output_dir /path \
        -class_list /path/.txt -creation_metadata /path/.csv
"""
import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd
from create_segments import create_segments


def parse_labelstudio(data):
    """Parse Label Studio data for start/stop labels.

    Args:
        data (json): JSON export from labelstudio for a project.
    Returns:
        pd.DataFrame: A dataframe of all relevant labels. Ignores
            clips that are unlabeled. Clips with a 'choice' become one
            "noise" row with an empty end, filled in from the metadata.
    """

    list_from_json = []

    for item_1 in data:
        filename = item_1['data']['audio']
        filename = Path(filename).name

        for item_2 in item_1['annotations']:
            # a 'choice' marks the whole clip as noise, ignoring any labels
            if any(item_3['type'] == 'choices' for item_3 in item_2['result']):
                list_from_json.append({
                    "ls_filename": filename,
                    "ls_rel_start": 0,
                    "ls_rel_end": float("nan"),
                    "label": "noise"})
                continue

            for item_3 in item_2['result']:
                # skips anything that is not a start/stop label
                if item_3['type'] != 'labels':
                    continue
                ls_rel_start = item_3['value']['start']
                ls_rel_end = item_3['value']['end']

                for item_4 in item_3['value']['labels']:
                    label = item_4
                    list_from_json.append({
                        "ls_filename": filename,
                        "ls_rel_start": ls_rel_start,
                        "ls_rel_end": ls_rel_end,
                        "label": label})

    ls_df = pd.DataFrame.from_dict(list_from_json)

    return ls_df


if __name__ == "__main__":

    PARSER = argparse.ArgumentParser(
        description='Input config path'
    )
    PARSER.add_argument('-exported_labels', type=str,
                        help='JSON exported from LabelStudio.')
    PARSER.add_argument('-output_dir', type=str,
                        help='Path to desired output directory.')
    PARSER.add_argument('-class_list', type=str,
                        help='Path to class list.')
    PARSER.add_argument('-creation_metadata', type=str,
                        help=('Path to metadata file from '
                              'expand_birdnet_detections.py'))
    ARGS = PARSER.parse_args()

    with open(ARGS.exported_labels, "r", encoding="utf-8") as file:
        labels_data = json.load(file)
    out_dir = ARGS.output_dir

    # comma separated list of classes
    class_list = ARGS.class_list
    output_metadata_path = os.path.join(out_dir, "metadata.csv")
    os.makedirs(out_dir, exist_ok=True)

    labels_df = parse_labelstudio(labels_data)

    with open(ARGS.creation_metadata, "r", encoding="utf-8") as meta:
        metadata = pd.read_csv(meta)
    merged_data = pd.merge(labels_df, metadata, on="ls_filename")
    # noise rows span the whole clip (metadata duration is in ms, like offset)
    merged_data["ls_rel_end"] = merged_data["ls_rel_end"].fillna(
        merged_data["duration"].astype(float) / 1000)

    merged_data["original_start_s"] = (
        merged_data["offset"].astype(float) / 1000
        + merged_data["ls_rel_start"].astype(float))
    merged_data["label_duration"] = (
        merged_data["ls_rel_end"] - merged_data["ls_rel_start"])
    # check for clips longer than 3s first, s we can use expand_window as-is
    segments_to_add = []

    for _, row in merged_data.iterrows():
        start = row["original_start_s"]
        duration = row["label_duration"]
        end = start + duration
        if duration <= 3:
            segments_to_add.append({
                "original_file_path": row["original_file_path"],
                "MANUAL ID*": row["label"],
                "OFFSET": start,
                "DURATION": duration})
        else:
            num_segments = math.ceil(duration / 3)
            total_segment_duration = num_segments * 3
            extra = total_segment_duration - duration
            first_segment_start = start - (extra / 2)
            for segment_num in range(num_segments):
                segment_start = first_segment_start + segment_num * 3
                segments_to_add.append({
                    "original_file_path": row["original_file_path"],
                    "MANUAL ID*": row["label"],
                    "OFFSET": segment_start,
                    "DURATION": 3.0})
    segment_dataframe = pd.DataFrame(segments_to_add)
    all_output_rows = []

    for original_file, filtered_labels in segment_dataframe.groupby(
        "original_file_path"
    ):

        output_rows = create_segments(
            original_file,
            filtered_labels.copy(),
            out_dir,
            class_list,
            we=True,
            randomize=False
        )

        if output_rows is not None:
            all_output_rows.append(output_rows)

    if all_output_rows:

        final_metadata = pd.concat(
            all_output_rows,
            ignore_index=True
        )

        final_metadata.to_csv(
            output_metadata_path,
            index=False
        )

        print(final_metadata)
        print(
            f"Created {len(final_metadata)} segments "
            f"in {out_dir}"
        )

    else:
        print("No segments were created.")
