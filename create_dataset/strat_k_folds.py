"""Split buowset into stratified k-folds.

Groups detections from the same site into 'groups'
and then determines the overall class distribution and
the class distribution for each 'group'. It allocates
all the groups to a 'fold' in a way where the folds
are roughly the same class distribution as the overall
dataset.

By default each original wav file ('original_path') is its own group.
If a site list is given with -sites, detections are instead grouped by
the site ID found in their original file path.

The class map is a YAML file of label name to int, e.g.:
    ALARM: 0
    Alarm: 0
    COOCOO: 1

Usage:
    python3 strat_k_folds.py /path/to/metadata.csv /path/to/class_map.yaml
    python3 strat_k_folds.py /path/to/metadata.csv /path/to/class_map.yaml \
        -sites /path/to/sites.txt

This script was edited with assistance from Claude Opus 5.5
"""
import argparse
import pandas as pd
import numpy as np
import yaml


from k_fold_split_copy import solve


# pylint: disable-next=too-many-locals
def create_strat_folds(df, class_map, site_ids=None):
    """Create grouped stratified k-folds.

    Args:
        df (pd.Dataframe): The metadata csv from when the dataset was created.
        class_map (dict): Label name to int, e.g. {'ALARM': 0, 'Alarm': 0}.
        site_ids (list, optional): Site names (found in original file path)
            to group by. If None, groups by 'original_path' instead.

    Returns:
        pd.DataFrame: The same metadata but with labels as ints and a new fold
            column to denote the fold that segment is apart of.
    """
    num_classes = max(class_map.values()) + 1
    group_column = 'original_path'
    if site_ids is not None:
        group_column = 'site_id'
        for index, row in df.iterrows():
            for site_id in site_ids:
                if site_id in row['original_path']:
                    df.loc[index, 'site_id'] = site_id
    print(df.head)
    original_df = df
    for class_name, class_int in class_map.items():
        df['label'] = df['label'].replace(class_name, class_int)
    # group is the subset of the index which is the wav file (or site)
    # they all come from
    grouped = df.groupby(group_column)
    group_names = []
    group_matrix = []
    for index, group in grouped:
        counts = np.zeros(num_classes, dtype=int)
        label_counts = group['label'].value_counts()
        for label, count in label_counts.items():
            counts[int(label)] = count
        group_matrix.append(counts)
        group_names.append(index)
    problem = np.array(group_matrix)
    solution = solve(problem, k=5, verbose=True)
    # the fold allocation for each 'group'
    print(f"solution {solution}")
    print(np.sum(problem, axis=0) / np.sum(problem))
    folds = [problem[solution == i] for i in range(5)]
    fold_percents = np.array(
        [np.sum(folds[i], axis=0) / np.sum(folds[i]) for i in range(5)]
    )
    # the % of each class in each fold
    print(f"Fold percents: {fold_percents}")
    print(folds)
    grouped_original = original_df.groupby(group_column)
    df_with_folds = pd.DataFrame()
    count = 0
    for i, group in grouped_original:
        group['fold'] = solution[count]
        df_with_folds = pd.concat([df_with_folds, group], ignore_index=True)
        count += 1
    return df_with_folds


def main(meta, class_map_path, sites=None):
    """Execute main script.

    Args:
        meta (str): Path to metadata csv from creating the dataset.
        class_map_path (str): Path to YAML file of label name to int.
        sites (str, optional): Path to sites to group by. If None,
            groups by original file path.
    """
    df = pd.read_csv(meta, index_col=0)
    with open(class_map_path, 'r', encoding='utf-8') as file:
        class_map = yaml.safe_load(file)
    site_ids = None
    if sites is not None:
        with open(sites, 'r', encoding='utf-8') as file:
            site_ids = [line.strip() for line in file.readlines()]
    df_with_folds = create_strat_folds(df, class_map, site_ids)
    df_with_folds.to_csv("sam_test_5-fold_meta.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Input Directory Path'
        )
    parser.add_argument('meta', type=str,
                        help='Path to metadata csv')
    parser.add_argument('class_map', type=str,
                        help='Path to YAML file of label name to int')
    parser.add_argument('-sites', type=str, default=None,
                        help=('Optional path to site list. If given, groups '
                              'by site instead of original file path.'))
    args = parser.parse_args()
    main(args.meta, args.class_map, args.sites)
