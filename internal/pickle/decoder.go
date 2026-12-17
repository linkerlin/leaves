package pickle

import (
	"bytes"
	"fmt"
	"io"
	"strconv"
)

const (
	maxPickleInstructions = 20_000_000
	maxPickleLineBytes    = 64 << 20
)

// Decoder implements decoding pickle file from `reader`. It reads op byte
// (pickle command), do command, push result in `machine` object. Main method is
// `Decode`
type Decoder struct {
	reader  io.Reader
	machine *machine
}

// NewDecoder creates decoder from io.Reader
func NewDecoder(r io.Reader) *Decoder {
	return &Decoder{
		reader:  r,
		machine: newPickleMachine(),
	}
}

// Decode reads pickle commands in loop and return top most result object on the
// machine's stack
func (d *Decoder) Decode() (interface{}, error) {
	nInstr := 0
	buf := make([]byte, 1)
loop:
	for {
		length, err := d.reader.Read(buf)
		if err != nil {
			return nil, err
		} else if length != 1 {
			return nil, fmt.Errorf("unexpected read")
		}

		nInstr++
		if nInstr > maxPickleInstructions {
			return nil, fmt.Errorf("pickle: instruction count exceeds limit %d", maxPickleInstructions)
		}
		switch buf[0] {
		case opMark:
			if err := d.machine.pushMark(); err != nil {
				return nil, err
			}
		case opPut:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			if err := d.machine.putMemory(string(line)); err != nil {
				return nil, err
			}
		case opGet:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			obj, err := d.machine.getMemory(string(line))
			if err != nil {
				return nil, err
			}
			if err := d.machine.push(obj); err != nil {
				return nil, err
			}
		case opGlobal:
			module, err := d.readLine()
			if err != nil {
				return nil, err
			}
			name, err := d.readLine()
			if err != nil {
				return nil, err
			}
			if err := d.machine.push(Global{Module: string(module), Name: string(name)}); err != nil {
				return nil, err
			}
		case opLong:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			l := len(line)
			if l < 2 || line[l-1] != 'L' {
				return nil, fmt.Errorf("unexpected long format: %s", line)
			}
			v, err := strconv.Atoi(string(line[:l-1]))
			if err != nil {
				return nil, fmt.Errorf("unexpected long format: %s", line)
			}
			if err := d.machine.push(v); err != nil {
				return nil, err
			}
		case opInt:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			v, err := strconv.Atoi(string(line))
			if err != nil {
				return nil, err
			}
			if err := d.machine.push(v); err != nil {
				return nil, err
			}
		case opFloat:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			v, err := strconv.ParseFloat(string(line), 64)
			if err != nil {
				return nil, err
			}
			if err := d.machine.push(v); err != nil {
				return nil, err
			}
		case opTuple:
			objs, err := d.machine.popMark()
			if err != nil {
				return nil, err
			}
			tuple := append(Tuple{}, objs...)
			if err := d.machine.push(tuple); err != nil {
				return nil, err
			}
		case opList:
			objs, err := d.machine.popMark()
			if err != nil {
				return nil, err
			}
			list := append(List{}, objs...)
			if err := d.machine.push(list); err != nil {
				return nil, err
			}
		case opAppend:
			el, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			obj, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			list, err := toList(obj, -1)
			if err != nil {
				return nil, err
			}
			list = append(list, el)
			if err := d.machine.push(list); err != nil {
				return nil, err
			}
		case opUnicode:
			line, err := d.readLine()
			if err != nil {
				return nil, err
			}
			if err := d.machine.push(decodeUnicode(line)); err != nil {
				return nil, err
			}
		case opReduce:
			args, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			callable, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			r := Reduce{Callable: callable}
			if t, ok := args.(Tuple); ok {
				r.Args = t
			} else {
				return nil, fmt.Errorf("reduce: unexpected args %v", args)
			}
			if err := d.machine.push(r); err != nil {
				return nil, err
			}
		case opNone:
			if err := d.machine.push(None{}); err != nil {
				return nil, err
			}
		case opBuild:
			args, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			obj, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			b := Build{Object: obj, Args: args}
			if err := d.machine.push(b); err != nil {
				return nil, err
			}
		case opDict:
			objs, err := d.machine.popMark()
			if err != nil {
				return nil, err
			}
			nObjs := len(objs)
			dict := make(Dict, nObjs/2)
			if nObjs%2 != 0 {
				return nil, fmt.Errorf("dict: expected even number of objects (got %d)", nObjs)
			}
			for i := 0; i < nObjs; i += 2 {
				unicode, err := toUnicode(objs[i], -1)
				if err != nil {
					return nil, err
				}
				key := string(unicode)
				dict[key] = objs[i+1]
			}
			if err := d.machine.push(dict); err != nil {
				return nil, err
			}
		case opSetitem:
			v, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			k, err := d.machine.pop()
			if err != nil {
				return nil, err
			}
			top, err := d.machine.back()
			if err != nil {
				return nil, err
			}
			dict, err := toDict(top)
			if err != nil {
				return nil, err
			}
			unicode, err := toUnicode(k, -1)
			if err != nil {
				return nil, err
			}
			key := string(unicode)
			dict[key] = v
		case opStop:
			break loop
		default:
			return nil, fmt.Errorf("unknown op code: %d", buf[0])
		}
	}
	return d.machine.back()
}

func (d *Decoder) readLine() ([]byte, error) {
	line := make([]byte, 0, 64)
	buf := make([]byte, 1)
	for {
		n, err := d.reader.Read(buf)
		if err != nil {
			return nil, err
		} else if n != 1 {
			return nil, fmt.Errorf("unexpected read")
		}
		if buf[0] == '\n' {
			break
		}
		if len(line) >= maxPickleLineBytes {
			return nil, fmt.Errorf("pickle: line exceeds limit %d", maxPickleLineBytes)
		}
		line = append(line, buf[0])
	}
	return line, nil
}

func decodeUnicode(rawString []byte) Unicode {
	// \u000a == \n
	ret := bytes.ReplaceAll(rawString, []byte{'\\', 'u', '0', '0', '0', 'a'}, []byte{'\n'})
	// \u005c' == \\
	ret = bytes.ReplaceAll(ret, []byte{'\\', 'u', '0', '0', '5', 'c'}, []byte{'\\'})
	return Unicode(ret)
}

// Opcodes (Protocol 0)
const (
	opMark    byte = '('
	opStop    byte = '.'
	opPop     byte = '0'
	opDup     byte = '2'
	opFloat   byte = 'F'
	opInt     byte = 'I'
	opLong    byte = 'L'
	opNone    byte = 'N'
	opPersid  byte = 'P'
	opReduce  byte = 'R'
	opString  byte = 'S'
	opUnicode byte = 'V'
	opAppend  byte = 'a'
	opBuild   byte = 'b'
	opGlobal  byte = 'c'
	opDict    byte = 'd'
	opGet     byte = 'g'
	opInst    byte = 'i'
	opList    byte = 'l'
	opPut     byte = 'p'
	opSetitem byte = 's'
	opTuple   byte = 't'
)
