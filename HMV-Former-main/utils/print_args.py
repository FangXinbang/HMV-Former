def print_args(args):
    print("\033[1m" + "Basic Config" + "\033[0m")
    # [已修复]：移除了 args.task_name，硬编码为 'long_term_forecast'
    print(f'  {"Task Name:":<20}{"long_term_forecast":<20}{"Is Training:":<20}{args.is_training:<20}')
    print(f'  {"Model ID:":<20}{args.model_id:<20}{"Model:":<20}{args.model:<20}')
    print()

    print("\033[1m" + "Data Loader" + "\033[0m")
    print(f'  {"Data:":<20}{args.data:<20}{"Root Path:":<20}{args.root_path:<20}')
    print(f'  {"Data Path:":<20}{args.data_path:<20}{"Features:":<20}{args.features:<20}')
    print(f'  {"Target:":<20}{args.target:<20}{"Freq:":<20}{args.freq:<20}')
    print(f'  {"Checkpoints:":<20}{args.checkpoints:<20}')
    print()

    # [已修复]：移除了 'if task_name...' 检查
    print("\033[1m" + "Forecasting Task" + "\033[0m")
    print(f'  {"Seq Len:":<20}{args.seq_len:<20}{"Label Len:":<20}{args.label_len:<20}')
    print(f'  {"Pred Len:":<20}{args.pred_len:<20}{"Seasonal Patterns:":<20}{args.seasonal_patterns:<20}')
    print(f'  {"Inverse:":<20}{args.inverse:<20}')
    print()

    # [已移除]：'imputation' 任务
    # [已移除]：'anomaly_detection' 任务

    print("\033[1m" + "Model Parameters" + "\033[0m")
    print(f'  {"Expand:":<20}{args.expand:<20}{"d_conv:":<20}{args.d_conv:<20}')
    print(f'  {"Top k:":<20}{args.top_k:<20}{"Num Kernels:":<20}{args.num_kernels:<20}')
    print(f'  {"Enc In:":<20}{args.enc_in:<20}{"Dec In:":<20}{args.dec_in:<20}')
    print(f'  {"C Out:":<20}{args.c_out:<20}{"d model:":<20}{args.d_model:<20}')
    print(f'  {"n heads:":<20}{args.n_heads:<20}{"e layers:":<20}{args.e_layers:<20}')
    print(f'  {"d layers:":<20}{args.d_layers:<20}{"d FF:":<20}{args.d_ff:<20}')
    print(f'  {"Moving Avg:":<20}{args.moving_avg:<20}{"Factor:":<20}{args.factor:<20}')
    print(f'  {"Distil:":<20}{args.distil:<20}{"Dropout:":<20}{args.dropout:<20}')
    print(f'  {"Embed:":<20}{args.embed:<20}{"Activation:":<20}{args.activation:<20}')
    print(
        f'  {"Channel Independence:":<20}{args.channel_independence:<20}{"Decomp Method:":<20}{args.decomp_method:<20}')
    print(f'  {"Use Norm:":<20}{args.use_norm:<20}{"Down Sampling Layers:":<20}{args.down_sampling_layers:<20}')

    # [!!! 修复点 !!!]：在 args.down_sampling_method 上应用 str()
    print(
        f'  {"Down Sampling Window:":<20}{args.down_sampling_window:<20}{"Down Sampling Method:":<20}{str(args.down_sampling_method):<20}')

    print(f'  {"Seg Len:":<20}{args.seg_len:<20}')
    print()

    print("\033[1m" + "Run Parameters" + "\033[0m")
    print(f'  {"Num Workers:":<20}{args.num_workers:<20}{"Itr:":<20}{args.itr:<20}')
    print(f'  {"Train Epochs:":<20}{args.train_epochs:<20}{"Batch Size:":<20}{args.batch_size:<20}')
    print(f'  {"Patience:":<20}{args.patience:<20}{"Learning Rate:":<20}{args.learning_rate:<20}')
    print(f'  {"Des:":<20}{args.des:<20}{"Loss:":<20}{args.loss:<20}')
    print(f'  {"Lradj:":<20}{args.lradj:<20}{"Use Amp:":<20}{args.use_amp:<20}')
    print()

    print("\033[1m" + "GPU" + "\033[0m")
    print(f'  {"Use GPU:":<20}{args.use_gpu:<20}{"GPU:":<20}{args.gpu:<20}')
    print(f'  {"GPU Type:":<20}{args.gpu_type:<20}{"Use Multi GPU:":<20}{args.use_multi_gpu:<20}')
    print(f'  {"Devices:":<20}{args.devices:<20}')
    print()

    print("\033[1m" + "De-stationary Projector Params" + "\033[0m")
    p_hidden_dims_str = ', '.join(map(str, args.p_hidden_dims))
    print(f'  {"P Hidden Dims:":<20}{p_hidden_dims_str:<20}{"P Hidden Layers:":<20}{args.p_hidden_layers:<20}')
    print()

    print("\033[1m" + "Metrics (DTW)" + "\033[0m")
    print(f'  {"Use DTW:":<20}{args.use_dtw:<20}')
    print()

    print("\033[1m" + "Augmentation" + "\033[0m")
    print(f'  {"Augmentation Ratio:":<20}{args.augmentation_ratio:<20}{"Seed:":<20}{args.seed:<20}')
    print()

    # 打印 HMV-Former的特定参数
    if args.model == 'HMV-Former':
        print("\033[1m" + "HMV-Former Specifics" + "\033[0m")
        print(f'  {"Patch Len:":<20}{args.patch_len:<20}{"Stride:":<20}{args.stride:<20}')
        print(f'  {"Hierarchical Patching:":<20}{args.use_hierarchical_patching:<20}')
        print(
            f'    {"Num Hier Layers:":<18}{args.num_hierarchical_layers:<20}{"Hier Patch Len:":<20}{args.hierarchical_patch_len:<20}')
        print(f'    {"Hier Stride:":<18}{args.hierarchical_stride:<20}')
        print(f'  {"Freq Processing:":<20}{args.use_freq_processing:<20}')
        print(f'  {"Pre-Patch Fusion:":<20}{args.use_pre_patch_freq_fusion:<20}')
        print(f'  {"TCA (Temporal Adapter):":<20}{args.use_tca:<20}{"TCA Factor:":<20}{args.tca_reduction_factor:<20}')
        print(f'  {"TCA-LagMix (Scheme B):":<20}{args.tca_use_lagmix:<20}')
        print(f'    {"LagMix Alpha:":<18}{args.tca_lagmix_alpha:<20}{"LRE TopK:":<20}{args.lre_topk:<20}')
        print(f'    {"LRE d_rel:":<18}{args.lre_d_rel:<20}')
        print(f'  {"Attn Logic Reg:":<20}{args.use_attn_l_reg:<20}')
        alphas_str = ', '.join(map(str, args.attn_l_reg_alphas))
        print(f'    {"Attn Reg Alphas:":<18}{alphas_str:<20}')
        print()