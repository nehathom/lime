import numbers


class LimeError(Exception):
    """Raise for errors"""


class LabelNotExplainedError(LimeError, KeyError):
    """Raised when an explanation is requested for a label that was not
    explained. Subclasses KeyError so existing ``except KeyError`` code
    keeps working."""

    def __str__(self):
        # KeyError.__str__ would wrap the message in quotes
        return str(self.args[0]) if self.args else ''


def check_labels(labels, num_classes):
    """Raises ValueError if any label is not a valid class index.

    Args:
        labels: iterable of labels requested by the user
        num_classes: number of columns returned by the classifier
    """
    bad = [label for label in labels
           if isinstance(label, bool)
           or not isinstance(label, numbers.Integral)
           or not 0 <= label < num_classes]
    if bad:
        msg = ('labels {} are not valid class indices: the classifier '
               'returned {} class probabilities, so labels must be integers '
               'in [0, {}]. Pass labels=... with valid indices, or '
               'top_labels=K to explain the K most likely classes.'.format(
                   bad, num_classes, num_classes - 1))
        if num_classes == 1:
            msg += (' A binary model with one sigmoid output should return '
                    'two columns, [1 - p, p], so that label 1 means the '
                    'positive class.')
        raise ValueError(msg)
