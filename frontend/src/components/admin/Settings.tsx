import { List, Datagrid, TextField, NumberField, BooleanField, EditButton, Create, Edit, SimpleForm, TextInput, NumberInput, BooleanInput } from 'react-admin';

export const SettingsList = () => (
    <List>
        <Datagrid rowClick="edit">
            <TextField source="id" label="ID" />
            <TextField source="name" label="Название профиля" />
            <NumberField source="weight_body" label="Вес: Мышцы" />
            <NumberField source="weight_equip" label="Вес: Инвентарь" />
            <NumberField source="weight_level" label="Вес: Уровень" />
            <BooleanField source="is_active" label="Активен?" />
            <EditButton />
        </Datagrid>
    </List>
);

export const SettingsCreate = () => (
    <Create>
        <SimpleForm>
            <TextInput source="name" label="Название профиля (например, 'Строгий профиль')" required fullWidth />
            <NumberInput source="weight_body" label="Вес Мышцы (0-1)" required fullWidth />
            <NumberInput source="weight_equip" label="Вес Инвентарь (0-1)" required fullWidth />
            <NumberInput source="weight_level" label="Вес Уровень (0-1)" required fullWidth />
            <BooleanInput source="is_active" label="Сделать активным?" />
        </SimpleForm>
    </Create>
);

export const SettingsEdit = () => (
    <Edit>
        <SimpleForm>
            <TextInput source="id" disabled />
            <TextInput source="name" label="Название профиля" required fullWidth />
            <NumberInput source="weight_body" label="Вес Мышцы (0-1)" required fullWidth />
            <NumberInput source="weight_equip" label="Вес Инвентарь (0-1)" required fullWidth />
            <NumberInput source="weight_level" label="Вес Уровень (0-1)" required fullWidth />
            <BooleanInput source="is_active" label="Сделать активным?" />
        </SimpleForm>
    </Edit>
);