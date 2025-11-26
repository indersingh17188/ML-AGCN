import logging

logger = logging.getLogger(__name__)

from ..tresnet import TResnetM_2AGCN, TResnetM_1AGCN



def create_model(args):
    """Create a model
    """
    model_params = {'args': args, 'num_classes': args.num_classes}
    args = model_params['args']
    args.model_name = args.model_name.lower()

    if args.model_name=='tresnet_m_2agcn':
        model = TResnetM_2AGCN(model_params)
    elif args.model_name=='tresnet_m_1agcn':
        model = TResnetM_1AGCN(model_params)
    else:
        print("model: {} not found !!".format(args.model_name))
        exit(-1)

    return model
