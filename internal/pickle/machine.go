package pickle

import "fmt"

const (
	maxPickleStackDepth    = 65536
	maxPickleMemoryEntries = 1_000_000
)

// machine represents pickle abstract machine with stack, marks and
// memory. It's used to represent unpickled object state while reading pickle file
// command by command
type machine struct {
	stack  []interface{}
	memory map[string]interface{}
	marks  []int
}

func newPickleMachine() *machine {
	return &machine{
		stack:  make([]interface{}, 0),
		memory: make(map[string]interface{}),
	}
}

func (m *machine) pushMark() error {
	if len(m.marks) >= maxPickleStackDepth {
		return fmt.Errorf("pickle: mark stack depth %d exceeds limit", len(m.marks))
	}
	m.marks = append(m.marks, len(m.stack))
	return nil
}

func (m *machine) popMark() ([]interface{}, error) {
	if len(m.marks) == 0 {
		return nil, fmt.Errorf("pickle: empty mark stack")
	}
	idx := m.marks[len(m.marks)-1]
	m.marks = m.marks[:len(m.marks)-1]
	if idx < 0 || idx > len(m.stack) {
		return nil, fmt.Errorf("pickle: invalid mark index %d (stack=%d)", idx, len(m.stack))
	}
	markedObjects := append([]interface{}(nil), m.stack[idx:]...)
	m.stack = m.stack[:idx]
	return markedObjects, nil
}

func (m *machine) push(obj interface{}) error {
	if len(m.stack) >= maxPickleStackDepth {
		return fmt.Errorf("pickle: stack depth %d exceeds limit", len(m.stack))
	}
	m.stack = append(m.stack, obj)
	return nil
}

func (m *machine) pop() (interface{}, error) {
	if len(m.stack) == 0 {
		return nil, fmt.Errorf("pickle: stack underflow")
	}
	obj := m.stack[len(m.stack)-1]
	m.stack = m.stack[:len(m.stack)-1]
	return obj, nil
}

func (m *machine) back() (interface{}, error) {
	if len(m.stack) == 0 {
		return nil, fmt.Errorf("pickle: empty stack")
	}
	return m.stack[len(m.stack)-1], nil
}

func (m *machine) putMemory(key string) error {
	if len(m.stack) == 0 {
		return fmt.Errorf("pickle: put on empty stack")
	}
	if _, exists := m.memory[key]; !exists && len(m.memory) >= maxPickleMemoryEntries {
		return fmt.Errorf("pickle: memo table exceeds limit %d", maxPickleMemoryEntries)
	}
	m.memory[key] = m.stack[len(m.stack)-1]
	return nil
}

func (m *machine) getMemory(key string) (interface{}, error) {
	val, ok := m.memory[key]
	if !ok {
		return nil, fmt.Errorf("pickle: unknown memo key %q", key)
	}
	return val, nil
}
