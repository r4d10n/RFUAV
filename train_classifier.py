from utils.trainer import CustomTrainer

def main():
    # Initialize the trainer with our custom configuration
    model = CustomTrainer(cfg='custom_train_config.yaml')

    # Start the training process
    model.train()

if __name__ == '__main__':
    main()
