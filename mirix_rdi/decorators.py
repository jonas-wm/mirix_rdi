
from functools import wraps
from oakley import *
import os


def check_function(condition):
    """
    Instantiate a wrapper function that checks a condition before executing the original function.

    Parameters
    ----------
    condition : bool | function
        The condition to check. If bool, directly used. If function, the function will be called with
        no arguments to get the condition value. If a boolean is returned, it will be used as the condition
        value. Else, the condition is considered not met unless an exception is raised.

    Returns
    -------
    A wrapper function that checks the condition before executing the original function.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):

            # 1. Check the condition
            if isinstance(condition, bool):
                condition_value = condition
            else:
                assert callable(condition), "Invalid decorator definition: condition must be a bool or a callable function."
                try:
                    condition_value = condition()
                    if isinstance(condition_value, bool):
                        exception = None
                    else:
                        condition_value = True  # If the condition function does not return a boolean, consider the condition met.
                except Exception as e:
                    condition_value = False
                    exception = e
            
            # 2. If the condition is met, execute the original function
            if condition_value:
                return func(*args, **kwargs)
            else:
                if exception is None:
                    raise RuntimeError(f"Condition not met for function '{func.__name__}'. Check decorator.")
                else:
                    Message(f"{cstr('ERROR').red()} in function '{func.__name__}': {str(exception)}", "!")
                    raise exception
        return wrapper
    return decorator


def check_imports(*package_names):
    """
    Decorator to check if a package is available before executing the original function.

    Parameters
    ----------
    package_names : str
        The names of the packages to check for availability.

    Returns
    -------
    A wrapper function that checks for the package availability before executing the original function.
    """
    def condition():
        for package_name in package_names:
            try:
                __import__(package_name)
            except ImportError:
                xrdi_str = f"`{cstr('xrdi_toolkit').green()}`"
                pip_command = cstr(f"pip install {package_name}").yellow()
                pip_command = f"`{pip_command}`"
                pip_command_xrdi = cstr("pip install xrdi_toolkit[full]").yellow()
                pip_command_xrdi = f"`{pip_command_xrdi}`"

                Message(f"Package '{package_name}' is not available. Please install it to use this function.", "!").par(
                    f"""
                    The {xrdi_str} is designed to be modular, allowing users to install only the packages they need.
                    However, some functions may require specific packages to work. If you encounter this error,
                    please install the required package using pip with {pip_command}, or install the full
                    toolkit requirements with {pip_command_xrdi} to get all optional dependencies.
                    """
                )

                raise ImportError(f"Package '{package_name}' is not available. Please install it to use this function, or ")

    return check_function(condition)


def check_paths(*env_vars, check_existence=True):
    """
    Decorator to check if the paths specified in the environment variables are valid before executing the original function.
    A path is considered valid if the environment variable is set and the path exists.

    Parameters
    ----------
    env_vars : str
        The names of the environment variables that contain the paths to check.
    check_existence : bool
        Whether to check for the existence of the paths. If False, only checks that the environment
        variables are set. Defaults to True.

    Returns
    -------
    A wrapper function that checks for the validity of the paths before executing the original function.
    """
    def condition():

        for env_var in env_vars:
            # 1. Check that the path exists
            if env_var not in os.environ:
                Message(f"Environment variable '{cstr(env_var).red()}' is not set. Please set it to a valid path to use this function.", "!")
                raise RuntimeError(f"Environment variable '{env_var}' is not set. Please set it to a valid path.")
            path = os.environ[env_var]
            if not os.path.exists(path) and check_existence:
                Message(f"Path specified in environment variable '{cstr(env_var).red()}' does not exist: {cstr(path).yellow()}. Please set it to a valid path to use this function.", "!")
                raise RuntimeError(f"Path specified in environment variable '{env_var}' does not exist: {path}")
        
    return check_function(condition)



if __name__ == "__main__":
    # Example usage of the check_function decorator


    # ----------------------- #
    # !-- Dummy functions --! #
    # ----------------------- #

    def numpy_is_available():
        import numpy
    
    def some_package_not_available():
        raise ImportError("Something is not available.")
    
    @check_function(numpy_is_available)
    def test_function_numpy():
        Message("Ok", "#")
    
    @check_function(some_package_not_available)
    def test_function_package():
        Message("This should not be printed.", "!")
    
    @check_imports("somefakepackage")
    def test_function_import():
        Message("This should not be printed.", "!")
    
    @check_paths("SOME_ENV_VAR")
    def test_function_env_var():
        pass
        #Message("This should not be printed.", "!")

    
    # ----------------------- #
    # !-- Condition check --! #
    # ----------------------- #

    Message.title("Successful condition", "#")
    try:
        test_function_numpy()
    except Exception as e:
        print(f"Error in test_function_numpy: {e}")
    
    Message.title("Failed condition", "!")
    try:
        test_function_package()
    except Exception as e:
        print(f"Error in test_function_package: {e}")

    # -------------------- #
    # !-- Import check --! #
    # -------------------- #
    
    Message.title("Failed import", "!")
    try:
        test_function_import()
    except Exception as e:
        print(f"Error in test_function_import: {e}")


    # ------------------ #
    # !-- Path check --! #
    # ------------------ #

    Message.title("Missing env var", "!")
    try:
        test_function_env_var()
    except Exception as e:
        print(f"Error in test_function_env_var: {e}")
    
    # set the env var now
    os.environ["SOME_ENV_VAR"] = "/path/that/does/not/exist"
    Message.title("Invalid env var", "!")
    try:
        test_function_env_var()
    except Exception as e:
        print(f"Error in test_function_env_var: {e}")
    
    # set the env var to a valid path (current directory)
    os.environ["SOME_ENV_VAR"] = "."
    Message.title("Valid env var", "#")
    try:
        test_function_env_var()
        Message("Environment variable is valid!", "#")
    except Exception as e:
        print(f"Error in test_function_env_var: {e}")
    