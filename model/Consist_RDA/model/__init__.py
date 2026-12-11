import logging
logger = logging.getLogger('base')


def create_model(opt):
    from .model_consistency import ConsistencyModel as M
    m = M(opt)
    logger.info('Model [{:s}] is created.'.format(m.__class__.__name__))
    return m


def create_model_val(opt):
    from model.Consist_RDA.model.model_consistency import ConsistencyModel as M
    m = M(opt)
    logger.info('Model [{:s}] is created.'.format(m.__class__.__name__))
    return m
