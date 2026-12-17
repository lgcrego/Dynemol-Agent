"""Expected, user-correctable failures: what went wrong, where, and how to fix it.

AgentError subclasses ValueError so existing callers that catch ValueError keep working.
The command-line entry point prints it as one block without a Python traceback
(use --debug to see the traceback).
"""


class AgentError(ValueError):
    def __init__(self, problem, *, stage=None, where=None, fix=None, details=()):
        self.problem, self.stage, self.where, self.fix = problem, stage, where, fix
        self.details = tuple(details)
        super().__init__(problem)

    def __str__(self):
        lines = [self.problem]
        lines += [f'  {d}' for d in self.details]
        if self.where:
            lines.append(f'Where: {self.where}')
        if self.fix:
            lines.append(f'Fix:   {self.fix}')
        return '\n'.join(lines)

    def as_dict(self):
        return dict(stage=self.stage, problem=self.problem, details=list(self.details),
                    where=None if self.where is None else str(self.where), fix=self.fix)


def report_failure(exc, command, stream):
    """Print one failure block for an expected error."""
    stage = getattr(exc, 'stage', None)
    head = f'{command.upper()} FAILED' + (f' [{stage}]' if stage else '')
    print(f'\n{head}\n{exc}\n(rerun with --debug for the Python traceback)', file=stream, flush=True)
