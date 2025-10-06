from utils.data.helper import loads, check_split_exists
from utils.data.input import load_split_datasets, train_val_test_split


def get_data_loader(PATHS, split_dir, tokenizer, context):
    print("Load all input data")
    input_dataset = loads(PATHS.input)
    if check_split_exists(split_dir):
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = load_split_datasets(split_dir, input_dataset, tokenizer=tokenizer)
    else:
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = train_val_test_split(input_dataset, shuffle=context.shuffle, save_path=split_dir, tokenizer=tokenizer)
    
    # Create DataLoaders
    train_loader, val_loader, test_loader, test_short_loader, test_long_loader = list(
        map(lambda x: x.get_loader(context.batch_size, shuffle=context.shuffle),
            [train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset]))

    return train_loader, val_loader, test_loader, test_short_loader, test_long_loader