class save_item:
    def __init__(self):
        self.config = None
        # self.fts = None
        self.labels_all = None
        self.idx_train = None
        self.idx_test = None
        # self.H = None
        self.class_amount = None
        # self.G = None

        self.train_loss = None
        self.train_acc = None
        self.test_loss = None
        self.test_acc = None

        self.best_model_wts = None
        self.best_preds = None

        # self.best_model_all = None
        # self.best_model_hiddenlayer_fea = None

        self.confusion_data_for_visual = None
        self.hidden_feature_for_visual = None
        self.condition_num = None
        self.all_condition_indices = None
        self.train_condition_indices = None
        self.this_condition_groups = None
        self.best_var_W = None
        self.best_var_H = None

        self.best_acc = None
        self.best_macro_precision = None
        self.best_micro_precision = None
        self.best_macro_recall = None
        self.best_micro_recall = None
        self.best_macro_F1 = None
        self.best_micro_F1 = None

    def get_saved_item(self):
        return self.config, self.class_amount, self.labels_all, self.idx_train, self.idx_test, self.train_loss, \
               self.train_acc, self.test_loss, self.test_acc, self.test_acc, self.best_preds, self.best_model_wts, \
               self.confusion_data_for_visual, self.hidden_feature_for_visual, self.best_acc, \
               self.best_macro_precision, self.best_micro_precision, self.best_macro_recall, \
               self.best_micro_recall, self.best_micro_recall, self.best_micro_F1

