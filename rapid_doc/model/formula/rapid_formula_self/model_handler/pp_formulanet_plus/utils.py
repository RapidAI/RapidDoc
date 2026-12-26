from rapid_doc.model.formula import fix_utils
from rapid_doc.model.formula.fix_utils import (
    PP_ENV_TYPES as ENV_TYPES,
    find_group_end as find_group_end,
    fix_latex_left_right as fix_latex_left_right,
    fix_left_right_pairs as fix_left_right_pairs,
    fix_mathring_font_arguments as fix_mathring_font_arguments,
    fix_pp_formulanet_latex as fix_pp_formulanet_latex,
    fix_unbalanced_braces as fix_unbalanced_braces,
    is_escaped as is_escaped,
    process_latex as process_latex,
    remove_unsupported_commands as remove_unsupported_commands,
    remove_up_commands as remove_up_commands,
)


def fix_latex_environments(s):
    return fix_utils.fix_latex_environments(s, ENV_TYPES)


def latex_rm_whitespace(s: str):
    return fix_utils.latex_rm_whitespace(s, ENV_TYPES)
