import os
import torch
import json

class Config:
    MODE: str = 'train' 
    PRESET: str = 'target_wiki_pg19'
    EXPERIMENT_NAME: str = 'exp_slm_wiki_pg19' 
    CHECKPOINT_ROOT: str = "./checkpoints"
    
    # 🌟 カンマ区切りで複数のデータセットとサブセット名を指定可能に拡張
    DATASET_PATH: str  = 'Salesforce/wikitext,emozilla/pg19'
    DATASET_NAME: str  = 'wikitext-103-raw-v1,none' 
    TEXT_COLUMN: str   = 'text'              
    CLEAN_TEXT: bool   = True                

    TOKENIZER_TYPE: str = 'unigram'  
    CREATE_TOKENIZER: bool = True 
    VOCAB_SIZE: int = 8000
    UNIGRAM_MODEL_PATH: str = ""

    GPU_IDS: str = "" 
    RESUME_TRAINING: bool = True
    INFERENCE_TARGET: str = 'base'
    
    MODEL_TYPE: str = 'emb_factor'
    SEQ_LEN: int = 1024          
    STRIDE: int = 256
    
    D_MODEL: int = 768
    N_LAYERS: int = 12
    N_HEADS: int = 12
    N_KV_HEADS: int = 12  
    EMBEDDING_DIM: int = 128
    ATTN_INTERMEDIATE_DIM: int = 128
    FFN_MULTIPLIER: float = 4.0 

    COMPILE_MODEL: bool = True               
    COMPILE_MODE: str = "max-autotune"       
    USE_GRAD_CHECKPOINT: bool = False        

    ACTIVATION_TYPE: str = 'swiglu'       
    NORM_TYPE: str = 'rmsnorm'            
    OPTIMIZER_TYPE: str = 'muon'          
    MUON_LR: float = 0.02
    
    USE_CURRICULUM: bool = True
    USE_DYNAMIC_STRIDE: bool = True       
    MIN_SEQ_LEN: int = 256
    CURRICULUM_STEPS: int = 5000

    USE_SLM: bool = True           
    SLM_KEEP_RATIO: float = 0.7    
    LABEL_SMOOTHING: float = 0.15
    
    AUTO_TUNE_BATCH: bool = True        
    MAX_TEST_BATCH_SIZE: int = 64       
    BASE_BATCH_SIZE: int = 128           
    BASE_DEVICE_BATCH_SIZE: int = 8

    FINETUNE_BATCH_SIZE: int = 32
    FINETUNE_DEVICE_BATCH_SIZE: int = 4
    FINETUNE_LR: float = 3e-5
    
    BASE_EXP_NAME: str = ""                 
    FINETUNE_DATA_DIR: str = "./finetune_data"
    FINETUNE_TRAIN_FILE: str = "train_A1.txt"
    FINETUNE_VAL_FILE: str = "val_A1.txt"
    WIKITEXT_MIX_MULTIPLIER: float = 1.0    
    INSERT_EOF_TOKEN: bool = True           
    ADD_SPECIAL_TOKENS: bool = False

    def __init__(self, overrides=None):
        self._setup(overrides)

    def _apply_presets(self, preset_name):
        if preset_name == 'ref_wikitext2':
            self.DATASET_NAME = 'wikitext-2-raw-v1'
            self.CREATE_TOKENIZER = True
            self.D_MODEL = 256
            self.N_LAYERS = 4
            self.N_HEADS = 4
            self.N_KV_HEADS = 4
            self.EMBEDDING_DIM = 64
            self.SEQ_LEN = 256
            self.STRIDE = 64
            self.MAX_STEPS = 5000
            self.EVAL_STEPS = 500
            self.BASE_BATCH_SIZE = 32
            self.USE_SLM = False
            self.USE_CURRICULUM = False
            self.USE_DYNAMIC_STRIDE = False
        elif preset_name == 'target_wikitext103':
            self.DATASET_NAME = 'wikitext-103-raw-v1'
            self.CREATE_TOKENIZER = False
            self.D_MODEL = 768
            self.N_LAYERS = 12
            self.N_HEADS = 12
            self.N_KV_HEADS = 12
            self.EMBEDDING_DIM = 128
            self.SEQ_LEN = 1024
            self.STRIDE = 256
            self.USE_SLM = True
            self.SLM_KEEP_RATIO = 0.7
            self.MAX_STEPS = 30000
            self.EVAL_STEPS = 1000
            self.USE_CURRICULUM = True
            self.USE_DYNAMIC_STRIDE = True
        elif preset_name == 'target_wiki_pg19': # 🌟 PG19用の追加プリセット
            self.DATASET_PATH = 'Salesforce/wikitext,emozilla/pg19'
            self.DATASET_NAME = 'wikitext-103-raw-v1,none'
            self.CREATE_TOKENIZER = True
            self.D_MODEL = 768
            self.N_LAYERS = 12
            self.N_HEADS = 12
            self.N_KV_HEADS = 12
            self.EMBEDDING_DIM = 128
            self.SEQ_LEN = 1024
            self.STRIDE = 256
            self.USE_SLM = True
            self.SLM_KEEP_RATIO = 0.7
            self.MAX_STEPS = 50000
            self.EVAL_STEPS = 1000
            self.USE_CURRICULUM = True
            self.USE_DYNAMIC_STRIDE = True

    def _setup(self, overrides=None):
        override_dict = {}
        if overrides is not None:
            override_dict = overrides
        else:
            override_file = "agent_overrides.py"
            if os.path.exists(override_file):
                try:
                    with open(override_file, "r", encoding="utf-8") as f:
                        local_env = {}
                        exec(f.read(), {}, local_env)
                        if "AGENT_OVERRIDES" in local_env:
                            override_dict = local_env["AGENT_OVERRIDES"]
                except Exception:
                    pass

        preset_to_use = override_dict.get('PRESET', self.PRESET)
        if preset_to_use:
            self._apply_presets(preset_to_use)

        for k, v in override_dict.items():
            setattr(self, k, v)

        if self.DATASET_PATH == 'wikitext':
            self.DATASET_PATH = 'Salesforce/wikitext'

        # 🌟 複数データセット対応のための ID 生成ロジック
        dataset_paths = [p.strip() for p in self.DATASET_PATH.split(',')]
        dataset_names = [n.strip() for n in (self.DATASET_NAME.split(',') if self.DATASET_NAME else [''] * len(dataset_paths))]
        combined = []
        for p, n in zip(dataset_paths, dataset_names):
            combined.append(n if n and n.lower() != 'none' else p.split('/')[-1])
        dataset_id = "_".join(combined)

        is_finetuning = (self.MODE == 'finetune')
        
        self.OPTIMIZER_BETAS = (0.9, 0.95)
        self.USE_EARLY_STOPPING = True 
        
        if not is_finetuning:
            self.active_lr = getattr(self, 'MUON_LR', 0.02) if getattr(self, 'OPTIMIZER_TYPE', 'adamw') == 'muon' else 5.0e-4
            self.WARMUP_STEPS = getattr(self, 'WARMUP_STEPS', 2000)
            self.DROPOUT = getattr(self, 'DROPOUT', 0.2)            
            self.WEIGHT_DECAY = getattr(self, 'WEIGHT_DECAY', 0.15)      
            self.WEIGHT_TYING = True      
            self.ROPE_POSITION_SCALE = 1.0
            self.MAX_STEPS = getattr(self, 'MAX_STEPS', 30000)         
            self.EVAL_STEPS = getattr(self, 'EVAL_STEPS', 1000)          
            self.EARLY_STOPPING_PATIENCE = 4
            self.active_eff_batch = self.BASE_BATCH_SIZE     
        else:
            self.active_lr = self.FINETUNE_LR
            self.WARMUP_STEPS = getattr(self, 'WARMUP_STEPS', 500)
            self.DROPOUT = getattr(self, 'DROPOUT', 0.1)
            self.WEIGHT_DECAY = getattr(self, "WEIGHT_DECAY", 0.01)
            self.OPTIMIZER_BETAS = (0.9, 0.999)
            self.WEIGHT_TYING = True
            self.ROPE_POSITION_SCALE = 1.0
            self.MAX_STEPS = getattr(self, 'MAX_STEPS', 5000)
            self.EVAL_STEPS = getattr(self, 'EVAL_STEPS', 500)
            self.EARLY_STOPPING_PATIENCE = 3
            self.active_eff_batch = self.FINETUNE_BATCH_SIZE

        dev_batch = self.FINETUNE_DEVICE_BATCH_SIZE if is_finetuning else self.BASE_DEVICE_BATCH_SIZE
        num_gpus = len(self.GPU_IDS.split(',')) if self.GPU_IDS else max(1, torch.cuda.device_count())
        self.device_batch_size = dev_batch * num_gpus
        self.accumulation_steps = max(1, self.active_eff_batch // max(1, self.device_batch_size))

        model_size_tag = f"{self.MODEL_TYPE}_L{self.N_LAYERS}_D{self.D_MODEL}"
        self.save_dir = os.path.join(self.CHECKPOINT_ROOT, dataset_id, model_size_tag, self.EXPERIMENT_NAME)
        
        if self.MODE == 'inference':
            found_inf_dir = ""
            for root, dirs, files in os.walk(self.CHECKPOINT_ROOT):
                if self.EXPERIMENT_NAME in dirs:
                    found_inf_dir = os.path.join(root, self.EXPERIMENT_NAME)
                    break
            if found_inf_dir:
                self.save_dir = found_inf_dir
                print(f"🎯 [Config] Inference mode: Auto-detected experiment folder recursively at: {self.save_dir}")

        self.BASE_DIR = ""
        if self.BASE_EXP_NAME:
            found_dir = ""
            for root, dirs, files in os.walk(self.CHECKPOINT_ROOT):
                if self.BASE_EXP_NAME in dirs:
                    found_dir = os.path.join(root, self.BASE_EXP_NAME)
                    break
            
            if found_dir:
                self.BASE_DIR = found_dir
                print(f"🎯 [Config] Automatically matched base model folder recursively at: {self.BASE_DIR}")
            else:
                self.BASE_DIR = os.path.join(self.CHECKPOINT_ROOT, dataset_id, model_size_tag, self.BASE_EXP_NAME)
        
        self.token_base_dir = os.path.join(self.save_dir, "tokens")
        self.token_train_dir = os.path.join(self.token_base_dir, "train")
        self.token_val_dir = os.path.join(self.token_base_dir, "val")
        self.load_checkpoint_dir = self.save_dir
        
        if getattr(self, 'UNIGRAM_MODEL_PATH', "") == "":
            self.UNIGRAM_MODEL_PATH = os.path.join(self.save_dir, f"custom_unigram_{self.VOCAB_SIZE}.model")
        elif not os.path.dirname(self.UNIGRAM_MODEL_PATH):
            self.UNIGRAM_MODEL_PATH = os.path.join(self.save_dir, self.UNIGRAM_MODEL_PATH)

        if self.BASE_DIR and not os.path.exists(self.UNIGRAM_MODEL_PATH) and not getattr(self, 'CREATE_TOKENIZER', False):
            candidate_path = os.path.join(self.BASE_DIR, f"custom_unigram_{self.VOCAB_SIZE}.model")
            if os.path.exists(candidate_path):
                self.UNIGRAM_MODEL_PATH = candidate_path
                print(f"🎯 [Config] Tokenizer model path auto-corrected to BASE: {self.UNIGRAM_MODEL_PATH}")
            else:
                import glob
                models = glob.glob(os.path.join(self.BASE_DIR, "*.model"))
                if models:
                    self.UNIGRAM_MODEL_PATH = models[0]
                    print(f"🎯 [Config] Tokenizer model auto-detected from BASE: {self.UNIGRAM_MODEL_PATH}")
            
    def save_config(self):
        os.makedirs(self.save_dir, exist_ok=True)
        config_dict = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        with open(os.path.join(self.save_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4)