import argparse

_DEPRECATED_MSG = "--old-flag is deprecated " "and has no effect."


class EngineArgs:
    @staticmethod
    def add_cli_args(parser):
        model_kwargs = get_kwargs(ModelConfig)
        model_group = parser.add_argument_group(
            title="ModelConfig",
            description=ModelConfig.__doc__,
        )
        if not some_condition():
            model_group.add_argument("--model", **model_kwargs["model"])
        model_group.add_argument("--runner", "-r", **model_kwargs["runner"])
        model_group.add_argument("--tags", **model_kwargs["tags"])
        model_group.add_argument("--shared", **model_kwargs["shared"])
        model_group.add_argument("--missing", **model_kwargs["no_such_field"])
        model_group.add_argument(
            "--old-flag", action=argparse.BooleanOptionalAction, default=None, help=_DEPRECATED_MSG
        )
        other_kwargs = get_kwargs(VllmConfig)["logging_config"]
        other_group = parser.add_argument_group("Other")
        other_group.add_argument("--logging-config", **other_kwargs, deprecated=True)
        return parser


class AsyncEngineArgs(EngineArgs):
    @staticmethod
    def add_cli_args(parser):
        parser = EngineArgs.add_cli_args(parser)
        parser.add_argument("--enable-log-requests", action="store_true", help="Enable logging requests.")
        return parser
