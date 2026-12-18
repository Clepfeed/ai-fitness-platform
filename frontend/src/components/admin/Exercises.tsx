'use client';

import { useState } from 'react';
import type { ComponentProps } from 'react';
import {
    Create,
    Datagrid,
    Edit,
    List,
    NumberInput,
    SelectInput,
    Show,
    SimpleForm,
    SimpleShowLayout,
    TextField,
    TextInput,
    Filter,
    useNotify,
    useRecordContext,
    useRefresh,
} from 'react-admin';
import {
    Box,
    Button,
    Chip,
    MenuItem,
    TextField as MuiTextField,
    Typography,
} from '@mui/material';

import { API_URL } from '@/lib/api';

interface MovementPattern {
    pattern: string;
    confidence: number;
    is_verified: boolean;
}

interface ExerciseRecord {
    id: number;
    title: string;
    desc?: string | null;
    desc_source?: string | null;
    body_part: string;
    equipment: string;
    level: string;
    type: string;
    is_compound: number;
    movement_patterns?: MovementPattern[];
}

const PATTERN_LABELS: Record<string, string> = {
    knee_dominant: 'Доминирование колена',
    hip_dominant: 'Доминирование таза',
    lunge_unilateral: 'Выпад / одностороннее',
    horizontal_push: 'Горизонтальный жим',
    vertical_push: 'Вертикальный жим',
    horizontal_pull: 'Горизонтальная тяга',
    vertical_pull: 'Вертикальная тяга',
    core_flexion_ext: 'Сгибание/разгибание корпуса',
    core_anti_movement: 'Анти-движение корпуса',
    rotation_spiral: 'Ротация / спираль',
    carry_locomotion: 'Переноска / локомоция',
    explosive_plyometric: 'Взрывное / плиометрика',
    mobility_stretch: 'Мобильность / растяжка',
    local_isolation: 'Локальная изоляция',
};

const PATTERN_CHOICES = Object.entries(PATTERN_LABELS).map(([id, name]) => ({ id, name }));

const LEVEL_CHOICES = [
    { id: 'Beginner', name: 'Beginner' },
    { id: 'Intermediate', name: 'Intermediate' },
    { id: 'Expert', name: 'Expert' },
];

const TYPE_CHOICES = [
    { id: 'Strength', name: 'Strength' },
    { id: 'Stretching', name: 'Stretching' },
    { id: 'Plyometrics', name: 'Plyometrics' },
    { id: 'Powerlifting', name: 'Powerlifting' },
    { id: 'Cardio', name: 'Cardio' },
    { id: 'Olympic Weightlifting', name: 'Olympic Weightlifting' },
    { id: 'Strongman', name: 'Strongman' },
];

const ExerciseFilter = (props: Omit<ComponentProps<typeof Filter>, 'children'>) => (
    <Filter {...props}>
        <TextInput label="Поиск по названию" source="title" alwaysOn />
        <SelectInput label="Паттерн движения" source="pattern" choices={PATTERN_CHOICES} alwaysOn />
    </Filter>
);

const PatternTags = ({ patterns }: { patterns?: MovementPattern[] }) => {
    if (!patterns || patterns.length === 0) {
        return <Typography variant="body2" color="text.secondary">—</Typography>;
    }
    return (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5 }}>
            {patterns.map((item) => (
                <Chip
                    key={item.pattern}
                    size="small"
                    color={item.is_verified ? 'success' : 'default'}
                    variant={item.is_verified ? 'filled' : 'outlined'}
                    label={`${PATTERN_LABELS[item.pattern] ?? item.pattern} · ${Math.round(item.confidence * 100)}%`}
                />
            ))}
        </Box>
    );
};

const PatternsField = ({ label }: { label?: string }) => {
    const record = useRecordContext<ExerciseRecord>();
    return (
        <Box aria-label={label}>
            <PatternTags patterns={record?.movement_patterns} />
        </Box>
    );
};

const DescCell = ({ label }: { label?: string }) => {
    const record = useRecordContext<ExerciseRecord>();
    const text = record?.desc?.trim() ?? '';
    return (
        <span title={text} aria-label={label}>
            {text ? (text.length > 80 ? `${text.slice(0, 80)}…` : text) : '—'}
        </span>
    );
};

async function adminFetch(path: string, init: RequestInit = {}) {
    const token = localStorage.getItem('token');
    const response = await fetch(`${API_URL}${path}`, {
        ...init,
        headers: {
            'Content-Type': 'application/json',
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
    });
    if (!response.ok) {
        let message = `HTTP ${response.status}`;
        try {
            const data = await response.json();
            message = data.detail ?? message;
        } catch {
            // ignore
        }
        throw new Error(message);
    }
    return response.json();
}

const PatternEditor = ({ record }: { record: ExerciseRecord }) => {
    const notify = useNotify();
    const refresh = useRefresh();
    const [patterns, setPatterns] = useState<MovementPattern[]>(
        record.movement_patterns ?? [],
    );
    const [selected, setSelected] = useState('');
    const [busy, setBusy] = useState(false);

    const available = PATTERN_CHOICES.filter(
        (choice) => !patterns.some((item) => item.pattern === choice.id),
    );

    const addPattern = () => {
        if (!selected) return;
        setPatterns((prev) => [
            ...prev,
            { pattern: selected, confidence: 1.0, is_verified: true },
        ]);
        setSelected('');
    };

    const removePattern = (code: string) => {
        setPatterns((prev) => prev.filter((item) => item.pattern !== code));
    };

    const savePatterns = async () => {
        setBusy(true);
        try {
            const updated = await adminFetch(`/api/admin/exercises/${record.id}/patterns`, {
                method: 'PUT',
                body: JSON.stringify({
                    patterns: patterns.map((item) => ({
                        pattern: item.pattern,
                        confidence: item.confidence,
                        is_verified: true,
                    })),
                }),
            });
            setPatterns(updated.movement_patterns ?? []);
            notify('Паттерны подтверждены и сохранены', { type: 'success' });
            refresh();
        } catch (error) {
            notify(`Ошибка сохранения паттернов: ${(error as Error).message}`, { type: 'error' });
        } finally {
            setBusy(false);
        }
    };

    const reclassify = async () => {
        setBusy(true);
        try {
            const updated = await adminFetch(`/api/admin/exercises/${record.id}/reclassify`, {
                method: 'POST',
            });
            setPatterns(updated.movement_patterns ?? []);
            notify('Паттерны пересчитаны моделью', { type: 'success' });
            refresh();
        } catch (error) {
            notify(`Ошибка пересчёта: ${(error as Error).message}`, { type: 'error' });
        } finally {
            setBusy(false);
        }
    };

    return (
        <Box sx={{ mt: 3, p: 2, border: '1px solid #e5e7eb', borderRadius: 2, bgcolor: '#fafafa' }}>
            <Typography variant="subtitle1" sx={{ fontWeight: 'bold' }}>
                Паттерны движения
            </Typography>
            <Typography variant="body2" color="text.secondary">
                Зелёные теги подтверждены вручную. Серые — предсказаны моделью и ждут проверки.
            </Typography>

            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75, my: 1.5 }}>
                {patterns.length > 0 ? (
                    patterns.map((item) => (
                        <Chip
                            key={item.pattern}
                            color={item.is_verified ? 'success' : 'default'}
                            variant={item.is_verified ? 'filled' : 'outlined'}
                            label={`${PATTERN_LABELS[item.pattern] ?? item.pattern} · ${Math.round(item.confidence * 100)}%`}
                            onDelete={() => removePattern(item.pattern)}
                        />
                    ))
                ) : (
                    <Typography variant="body2" color="text.secondary">
                        Паттернов пока нет — добавьте вручную или пересчитайте моделью.
                    </Typography>
                )}
            </Box>

            <Box sx={{ display: 'flex', flexDirection: { xs: 'column', sm: 'row' }, gap: 1, alignItems: { sm: 'center' } }}>
                <MuiTextField
                    select
                    size="small"
                    label="Добавить паттерн"
                    value={selected}
                    onChange={(event) => setSelected(event.target.value)}
                    sx={{ minWidth: 280 }}
                >
                    {available.map((choice) => (
                        <MenuItem key={choice.id} value={choice.id}>
                            {choice.name}
                        </MenuItem>
                    ))}
                </MuiTextField>
                <Button type="button" variant="outlined" onClick={addPattern} disabled={!selected || busy}>
                    Добавить
                </Button>
                <Button type="button" variant="contained" onClick={savePatterns} disabled={busy}>
                    Подтвердить и сохранить
                </Button>
                <Button type="button" variant="outlined" color="warning" onClick={reclassify} disabled={busy}>
                    Пересчитать моделью
                </Button>
            </Box>
        </Box>
    );
};

const PatternEditorConnected = () => {
    const record = useRecordContext<ExerciseRecord>();
    if (!record) {
        return null;
    }
    return <PatternEditor key={record.id} record={record} />;
};

const ExerciseForm = ({ create = false }: { create?: boolean }) => (
    <SimpleForm>
        <TextInput source="title" label="Название" required fullWidth />
        <TextInput
            source="desc"
            label="Описание"
            multiline
            minRows={4}
            fullWidth
            helperText={
                create
                    ? 'Паттерны будут автоматически предсказаны моделью сразу после создания.'
                    : 'Описание можно обновить и затем пересчитать паттерны моделью.'
            }
        />
        {!create && (
            <TextInput source="desc_source" label="Источник описания" disabled />
        )}
        <TextInput source="body_part" label="Мышца" required />
        <TextInput source="equipment" label="Инвентарь" required />
        <SelectInput source="level" label="Уровень" choices={LEVEL_CHOICES} defaultValue="Beginner" />
        <SelectInput source="type" label="Тип" choices={TYPE_CHOICES} defaultValue="Strength" />
        <NumberInput source="is_compound" label="Базовое (1) / изолирующее (0)" min={0} max={1} step={1} defaultValue={0} />
        {!create && <PatternEditorConnected />}
    </SimpleForm>
);

export const ExerciseShow = () => (
    <Show>
        <SimpleShowLayout>
            <TextField source="id" label="ID" />
            <TextField source="title" label="Название" />
            <TextField source="body_part" label="Мышца" />
            <TextField source="equipment" label="Инвентарь" />
            <TextField source="level" label="Уровень" />
            <TextField source="type" label="Тип" />
            <TextField source="desc_source" label="Источник описания" />
            <TextField source="desc" label="Описание" />
            <PatternsField label="Паттерны движения" />
        </SimpleShowLayout>
    </Show>
);

export const ExerciseList = () => (
    <List filters={<ExerciseFilter />} perPage={25}>
        <Datagrid rowClick="show">
            <TextField source="id" label="ID" />
            <TextField source="title" label="Название" />
            <TextField source="body_part" label="Мышца" />
            <TextField source="equipment" label="Инвентарь" />
            <TextField source="level" label="Уровень" />
            <TextField source="type" label="Тип" />
            <TextField source="desc_source" label="Источник" />
            <DescCell label="Описание" />
            <PatternsField label="Паттерны" />
        </Datagrid>
    </List>
);

export const ExerciseCreate = () => (
    <Create redirect="show">
        <ExerciseForm create />
    </Create>
);

export const ExerciseEdit = () => (
    <Edit>
        <ExerciseForm />
    </Edit>
);
