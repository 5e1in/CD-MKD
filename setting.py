cifar100_teacher_model_name = {
        'resnet32x4' : ['cifar100-resnet32x4-0', 'cifar100-resnet32x4-1', 'cifar100-resnet32x4-2'],
        'vgg13' : ['cifar100-vgg13-0', 'cifar100-vgg13-1', 'cifar100-vgg13-2'],
        'wrn_40_2' : ['cifar100-wrn_40_2-0', 'cifar100-wrn_40_2-1', 'cifar100-wrn_40_2-2'],
}



# ------------- teacher net --------------------#

teacher_model_path_dict = {
    'cifar100-resnet32x4-0': 'teachers/models/resnet32x4_cifar100_0/resnet32x4_best.pth',
    'cifar100-resnet32x4-1': 'teachers/models/resnet32x4_cifar100_1/resnet32x4_best.pth',
    'cifar100-resnet32x4-2': 'teachers/models/resnet32x4_cifar100_2/resnet32x4_best.pth',
    'cifar100-vgg13-0': 'teachers/models/vgg13_cifar100_0/vgg13_best.pth',
    'cifar100-vgg13-1': 'teachers/models/vgg13_cifar100_1/vgg13_best.pth',
    'cifar100-vgg13-2': 'teachers/models/vgg13_cifar100_2/vgg13_best.pth',
    'cifar100-wrn_40_2-0': 'teachers/models/wrn_40_2_cifar100_0/wrn_40_2_best.pth',
    'cifar100-wrn_40_2-1': 'teachers/models/wrn_40_2_cifar100_1/wrn_40_2_best.pth',
    'cifar100-wrn_40_2-2': 'teachers/models/wrn_40_2_cifar100_2/wrn_40_2_best.pth',
}

