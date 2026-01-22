from typing import List, Optional, Union


def process_data(data: List[Union[int, str, None]]) -> List[int]:
    result = []
    for item in data:
        if isinstance(item, int):
            if item % 2 == 0:
                result.append(item**2)
        elif isinstance(item, str):
            if item.isdigit():
                num = int(item)
                if num % 2 == 0:
                    result.append(num**2)
    return result


test_data = [1, "2", "3", None, 4, "ciao", 6]
print(process_data(test_data))
