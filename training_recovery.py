"""Choose a verified latest checkpoint for an explicit training restart."""

from pathlib import Path


def configure_resume(cfg):
    out = Path(cfg['output_dir'])
    last = out / 'last'
    if not last.is_symlink():
        if list(out.glob('step-*/.metadata')):
            raise RuntimeError('Checkpoint exists without a valid last link; inspect before recovery')
        cfg['resume_step'] = 0
        cfg['resume_training'] = True
        return cfg
    target = last.resolve()
    if target.parent != out.resolve() or not target.name.startswith('step-'):
        raise ValueError('Latest checkpoint must stay inside this stage output')
    number = target.name[5:]
    if not number.isdigit() or not (target / '.metadata').is_file():
        raise ValueError('Latest checkpoint is incomplete')
    step = int(number)
    if not 0 < step <= cfg['max_steps']:
        raise ValueError('Invalid checkpoint step')
    cfg.update(init_dit=str(target), resume_step=step, resume_training=True)
    return cfg
